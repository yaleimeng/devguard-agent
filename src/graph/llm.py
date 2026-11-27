"""大模型客户端工厂与高鲁棒 LCEL 结构化输出封装。

针对局域网私有化部署模型（如 qwen3.8-27B / vLLM / Ollama / SGLang）：
- 统一采用 OpenAI 兼容协议（ChatOpenAI）；
- 结构化输出优先采用 LangChain LCEL (`prompt | llm.with_structured_output(...)`)；
- 当局域网推理服务不完全支持 strict json_schema 或 function_calling 时，
  自动降级为带 JSON 提取与 Pydantic 校验的容错模式，保证现场演示零报错。
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

TModel = TypeVar("TModel", bound=BaseModel)


def _is_local_or_private_url(base_url: str) -> bool:
    """判断大模型端点是否为本机回环或局域网私有地址。

    用于决定是否显式禁用 httpx 环境变量代理（trust_env=False），
    避免终端中的 http_proxy/https_proxy 劫持局域网/本机私有化推理请求。
    """
    hostname = (urlparse(base_url).hostname or "").strip().lower()
    if not hostname:
        return False
    if hostname in {"localhost", "localhost.localdomain"} or hostname.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local


def create_chat_model(settings: Settings | None = None, temperature: float | None = None) -> ChatOpenAI:
    """创建 OpenAI 兼容协议的 ChatOpenAI 实例。"""
    cfg = settings or get_settings()
    client_kwargs: dict[str, Any] = {}
    if _is_local_or_private_url(cfg.llm_base_url):
        # 局域网/本机推理服务强制直连，绕过终端可能存在的 http_proxy/https_proxy
        client_kwargs["http_client"] = httpx.Client(trust_env=False, timeout=cfg.llm_timeout_sec)
        client_kwargs["http_async_client"] = httpx.AsyncClient(
            trust_env=False,
            timeout=cfg.llm_timeout_sec,
        )
    if not cfg.llm_enable_thinking:
        # 兼容 vLLM/Qwen3 等开启 --reasoning-parser 的服务，关闭默认长思考链以降低延迟
        client_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}

    return ChatOpenAI(
        model=cfg.llm_model,
        api_key=cfg.llm_api_key,
        base_url=cfg.llm_base_url,
        temperature=cfg.llm_temperature if temperature is None else temperature,
        timeout=cfg.llm_timeout_sec,
        max_retries=2,
        **client_kwargs,
    )


def extract_token_usage(message: Any) -> tuple[int, int, int]:
    """从 LangChain AIMessage 或原始返回中提取 (prompt_tokens, completion_tokens, total_tokens)。"""
    if message is None:
        return 0, 0, 0

    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict):
        prompt = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        completion = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        return prompt, completion, total

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or resp_meta.get("usage") or {}
        if isinstance(token_usage, dict):
            prompt = int(token_usage.get("prompt_tokens") or token_usage.get("input_tokens") or 0)
            completion = int(
                token_usage.get("completion_tokens") or token_usage.get("output_tokens") or 0
            )
            total = int(token_usage.get("total_tokens") or (prompt + completion))
            return prompt, completion, total

    return 0, 0, 0


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int, settings: Settings | None = None) -> float:
    """根据配置的百万 Token 单价估算费用（美元）。"""
    cfg = settings or get_settings()
    cost = (prompt_tokens / 1_000_000.0) * cfg.llm_input_cost_per_1m + (
        completion_tokens / 1_000_000.0
    ) * cfg.llm_output_cost_per_1m
    return round(cost, 6)


def _extract_json_payload(text: str) -> dict[str, Any]:
    """从可能包含 <think>...</think> 或 Markdown 代码块的模型回复中稳健提取 JSON。"""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(cleaned[start : end + 1])

    raise ValueError(f"无法从模型回复中提取有效 JSON：{cleaned[:300]}")


async def invoke_structured_chain(
    prompt: ChatPromptTemplate,
    schema_cls: type[TModel],
    variables: dict[str, Any],
    settings: Settings | None = None,
) -> tuple[TModel, tuple[int, int, int]]:
    """通过 LCEL 调用大模型并强制输出 Pydantic 结构化契约。

    返回 (parsed_model, (prompt_tokens, completion_tokens, total_tokens))。
    """
    cfg = settings or get_settings()
    llm = create_chat_model(cfg)

    methods_to_try: list[str]
    if cfg.llm_structured_mode == "function_calling":
        methods_to_try = ["function_calling", "json_fallback"]
    elif cfg.llm_structured_mode == "json_mode":
        methods_to_try = ["json_mode", "json_fallback"]
    else:
        methods_to_try = ["function_calling", "json_mode", "json_fallback"]

    last_error: Exception | None = None

    for method in methods_to_try:
        try:
            if method in {"function_calling", "json_mode"}:
                structured_llm = llm.with_structured_output(
                    schema_cls,
                    method=method,
                    include_raw=True,
                )
                chain = prompt | structured_llm
                result = await chain.ainvoke(variables)
                parsed = result.get("parsed") if isinstance(result, dict) else result
                raw_msg = result.get("raw") if isinstance(result, dict) else None
                if isinstance(parsed, schema_cls):
                    return parsed, extract_token_usage(raw_msg)
                if isinstance(raw_msg, AIMessage) and isinstance(raw_msg.content, str):
                    data = _extract_json_payload(raw_msg.content)
                    return schema_cls.model_validate(data), extract_token_usage(raw_msg)
                raise ValueError(f"结构化返回解析为空：{result}")

            # 兜底方案：将 JSON Schema 明确附在提示词中并通过 LCEL + Pydantic 严格验证
            schema_json = json.dumps(schema_cls.model_json_schema(), ensure_ascii=False, indent=2)
            fallback_prompt = ChatPromptTemplate.from_messages(
                list(prompt.messages)
                + [
                    (
                        "human",
                        "请严格仅输出一个符合以下 JSON Schema 的纯 JSON 对象，不要包含额外解释：\n{schema_json}",
                    )
                ]
            )
            chain = fallback_prompt | llm
            ai_msg = await chain.ainvoke({**variables, "schema_json": schema_json})
            content = ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
            data = _extract_json_payload(content)
            return schema_cls.model_validate(data), extract_token_usage(ai_msg)
        except Exception as exc:
            last_error = exc
            logger.warning("结构化调用模式 [%s] 失败，尝试下一种兼容模式：%s", method, exc)

    raise RuntimeError(f"所有结构化输出模式均失败：{last_error}") from last_error

