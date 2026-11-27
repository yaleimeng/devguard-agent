"""DevGuard-Agent FastAPI 异步服务入口。

对外提供标准 REST API 与 Server-Sent Events (SSE) 流式进度接口，
可直接对接外部研发管理平台（如 .NET / ASP.NET Core 后端）或内置单文件 HTML 审批工作台。
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from src.config import get_settings
from src.graph.builder import DevGuardRunner
from src.graph.observability import MetricsStore
from src.graph.presets import PRESET_SCENARIOS
from src.mcp_server.guardrails import SecurityViolationError, WorkspaceGuard
from src.schemas import (
    HumanDecision,
    MetricsSummaryResponse,
    PresetScenario,
    TaskCreateRequest,
    TaskStatusResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(
    title="DevGuard-Agent 企业级可控研发智能体 API",
    description=(
        "基于 **LangGraph（StateGraph + Checkpointer + interrupt）** 与 **MCP 安全沙箱工具** 构建的研发智能体微服务。\n\n"
        "核心能力：\n"
        "- 需求拆解与 Pydantic 强结构化契约输出\n"
        "- Human-in-the-Loop 跨进程持久化挂起与人工审批（批准 / 打回修订 / 终止）\n"
        "- MCP 协议受控改码、沙箱 pytest 自动验证与失败自愈熔断闭环\n"
        "- 标准 REST + SSE 流式推送，便于与现有 .NET / Java / Web 研发平台无缝集成"
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_runner() -> DevGuardRunner:
    return DevGuardRunner(settings=get_settings())


def _format_sse(event: str, data: Any) -> str:
    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {payload}\n\n"


@app.get("/", include_in_schema=False)
async def serve_dashboard() -> FileResponse:
    """托管零构建单文件 HTML 审批与 Diff 演示台。"""
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="未找到前端演示台静态文件")
    return FileResponse(index_file, media_type="text/html; charset=utf-8")


@app.get("/api/v1/health", tags=["系统与配置"], summary="服务健康检查与当前运行时配置")
async def health_check() -> dict[str, Any]:
    """返回当前模型配置、持久化后端、工具传输协议及演练模式状态。"""
    cfg = get_settings()
    return {
        "status": "ok",
        "llm_model": cfg.llm_model,
        "llm_base_url": cfg.llm_base_url,
        "checkpoint_backend": cfg.checkpoint_backend,
        "tool_transport": cfg.tool_transport,
        "mock_mode": cfg.mock_mode,
        "max_retries": cfg.max_retries,
        "workspace": cfg.workspace_dir.name,
    }


@app.get(
    "/api/v1/presets",
    response_model=list[PresetScenario],
    tags=["演示场景与沙箱"],
    summary="获取内置一键演示业务场景",
)
async def list_presets() -> list[PresetScenario]:
    """返回预置的新需求开发与线上缺陷自愈两个典型企业业务场景。"""
    return PRESET_SCENARIOS


@app.post(
    "/api/v1/sandbox/reset",
    tags=["演示场景与沙箱"],
    summary="一键重置沙箱业务仓库至干净基线",
)
async def reset_sandbox() -> dict[str, str]:
    """将受限业务靶场仓库还原为初始基线状态，便于反复演示与评测。"""
    guard = WorkspaceGuard(settings=get_settings())
    msg = guard.reset_workspace()
    return {"message": msg}


@app.get(
    "/api/v1/sandbox/files",
    tags=["演示场景与沙箱"],
    summary="列出沙箱仓库文件或读取指定文件源码",
)
async def inspect_sandbox(
    rel_path: str | None = Query(default=None, description="可选相对路径；不传则返回文件清单")
) -> dict[str, Any]:
    """受控查看沙箱仓库内的文件列表或源码（强制经过路径安全守卫）。"""
    guard = WorkspaceGuard(settings=get_settings())
    if not rel_path:
        return {"files": guard.list_files()}
    try:
        content = guard.read_file_lines(rel_path)
        return {"rel_path": rel_path, "content": content}
    except SecurityViolationError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post(
    "/api/v1/tasks",
    response_model=TaskStatusResponse,
    tags=["研发智能体任务"],
    summary="创建并启动研发任务（同步等待至人工审批挂起点）",
)
async def create_task(req: TaskCreateRequest) -> TaskStatusResponse:
    """适合外部 .NET / 后端调度系统通过标准 REST 接口提交任务并获取待审批方案。"""
    runner = _get_runner()
    try:
        return await runner.start_task(
            requirement=req.requirement,
            thread_id=req.thread_id,
            max_retries=req.max_retries,
            reset_sandbox=req.reset_sandbox,
        )
    except Exception as exc:
        logger.exception("创建研发任务失败")
        raise HTTPException(status_code=500, detail=f"任务执行异常：{exc}") from exc


@app.post(
    "/api/v1/tasks/stream",
    tags=["研发智能体任务"],
    summary="流式创建研发任务（SSE 实时推送状态机节点流转）",
)
async def create_task_stream(req: TaskCreateRequest) -> StreamingResponse:
    """通过 Server-Sent Events 持续推送节点执行事件，直至挂起等待人工审批或完成。"""
    runner = _get_runner()

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for item in runner.stream_task_start(
                requirement=req.requirement,
                thread_id=req.thread_id,
                max_retries=req.max_retries,
                reset_sandbox=req.reset_sandbox,
            ):
                yield _format_sse(item["event"], item["data"])
        except Exception as exc:
            logger.exception("流式任务执行异常")
            yield _format_sse("error", {"message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get(
    "/api/v1/tasks/{thread_id}",
    response_model=TaskStatusResponse,
    tags=["研发智能体任务"],
    summary="查询任务持久化快照（支持跨进程重启恢复）",
)
async def get_task_status(thread_id: str) -> TaskStatusResponse:
    """直接从 LangGraph Checkpointer 读取指定线程的持久化状态与待审批载荷。"""
    runner = _get_runner()
    try:
        return await runner.get_task_status(thread_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post(
    "/api/v1/tasks/{thread_id}/decision",
    response_model=TaskStatusResponse,
    tags=["人工审批与中断恢复"],
    summary="提交人工审批结论并恢复状态机执行（REST 同步版）",
)
async def submit_human_decision(thread_id: str, decision: HumanDecision) -> TaskStatusResponse:
    """通过 LangGraph Command(resume=...) 唤醒挂起的任务（批准执行 / 打回重规划 / 终止）。"""
    runner = _get_runner()
    try:
        return await runner.resume_task(thread_id, decision)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("恢复任务执行失败")
        raise HTTPException(status_code=500, detail=f"审批恢复异常：{exc}") from exc


@app.post(
    "/api/v1/tasks/{thread_id}/decision/stream",
    tags=["人工审批与中断恢复"],
    summary="流式提交人工审批结论并实时推送编码、验证与自愈进度（SSE 版）",
)
async def submit_human_decision_stream(
    thread_id: str, decision: HumanDecision
) -> StreamingResponse:
    """唤醒 interrupt() 挂起的线程，实时流式推送 Coder / Verifier / Diagnoser / Reporter 进展。"""
    runner = _get_runner()

    async def event_generator() -> AsyncIterator[str]:
        try:
            async for item in runner.stream_task_resume(thread_id, decision):
                yield _format_sse(item["event"], item["data"])
        except KeyError as exc:
            yield _format_sse("error", {"message": str(exc)})
        except Exception as exc:
            logger.exception("流式审批恢复异常")
            yield _format_sse("error", {"message": str(exc)})

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get(
    "/api/v1/metrics/summary",
    response_model=MetricsSummaryResponse,
    tags=["可观测与评测统计"],
    summary="获取全局任务成功率、响应耗时及 Token 成本汇总",
)
async def get_metrics_summary() -> MetricsSummaryResponse:
    """聚合查询历史运行记录，输出最终成功率、首次通过率、自愈次数及 Token 统计。"""
    store = MetricsStore(settings=get_settings())
    return store.get_summary()
