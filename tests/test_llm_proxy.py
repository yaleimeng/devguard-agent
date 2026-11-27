"""大模型客户端局域网/本机直连绕过环境代理的单元测试。"""

from __future__ import annotations

import pytest

from src.config import Settings
from src.graph.llm import _is_local_or_private_url, create_chat_model


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://127.0.0.1:9699/v1", True),
        ("http://localhost:8000/v1", True),
        ("http://[::1]:8000/v1", True),
        ("http://192.168.1.100:8000/v1", True),
        ("http://172.28.202.21:9699/v1", True),
        ("http://10.0.0.5:8000/v1", True),
        ("http://vllm.local:8000/v1", True),
        ("https://api.openai.com/v1", False),
        ("https://8.8.8.8/v1", False),
        ("", False),
    ],
)
def test_is_local_or_private_url(url: str, expected: bool) -> None:
    assert _is_local_or_private_url(url) is expected


def test_create_chat_model_bypasses_env_proxy_for_local_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("http_proxy", "http://192.168.27.85:3082")
    monkeypatch.setenv("https_proxy", "http://192.168.27.85:3082")
    cfg = Settings(llm_base_url="http://127.0.0.1:9699/v1", llm_api_key="EMPTY")

    model = create_chat_model(cfg)
    assert model.http_client is not None
    assert model.http_async_client is not None
    assert model.http_client._trust_env is False
    assert model.http_async_client._trust_env is False


def test_create_chat_model_keeps_default_proxy_for_public_url() -> None:
    cfg = Settings(llm_base_url="https://api.openai.com/v1", llm_api_key="sk-test")

    model = create_chat_model(cfg)
    assert model.http_client is None
    assert model.http_async_client is None


def test_create_chat_model_thinking_toggle() -> None:
    cfg_off = Settings(llm_base_url="http://127.0.0.1:9699/v1", llm_enable_thinking=False)
    model_off = create_chat_model(cfg_off)
    assert model_off.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}

    cfg_on = Settings(llm_base_url="http://127.0.0.1:9699/v1", llm_enable_thinking=True)
    model_on = create_chat_model(cfg_on)
    assert model_on.extra_body is None
