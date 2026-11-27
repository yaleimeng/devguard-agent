"""LangGraph StateGraph 组装、Checkpointer 工厂与统一执行器。

对外屏蔽底层持久化驱动差异（SQLite / PostgreSQL），同时为 FastAPI（REST/SSE）
和 CLI 提供一致的任务启动、流式推送、状态查询与 interrupt() 恢复接口。
"""

from __future__ import annotations

import logging
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.config import Settings, get_settings
from src.graph.nodes import (
    approval_gate_node,
    coder_node,
    diagnoser_node,
    escalation_node,
    planner_node,
    reporter_node,
    verifier_node,
)
from src.graph.observability import MetricsStore
from src.graph.state import AgentState
from src.mcp_server.guardrails import WorkspaceGuard
from src.schemas import (
    DiagnosisResult,
    HumanDecision,
    NodeMetric,
    TaskPlan,
    TaskStatusResponse,
    VerificationReport,
)

logger = logging.getLogger(__name__)


def _route_after_approval(state: AgentState) -> str:
    """审批节点后的条件路由。"""
    action = state.get("human_action", "abort")
    if action == "approve":
        return "coder"
    if action == "revise":
        return "planner"
    return END


def _route_after_verify(state: AgentState) -> str:
    """沙箱验证节点后的条件路由（通过交付 / 自愈重试 / 熔断转人工）。"""
    verification = state.get("verification") or {}
    if verification.get("passed"):
        return "reporter"
    retry_count = int(state.get("retry_count", 0))
    max_retries = int(state.get("max_retries", get_settings().max_retries))
    if retry_count < max_retries:
        return "diagnoser"
    return "escalation"


def build_state_graph() -> StateGraph:
    """构建未编译的 DevGuard-Agent LangGraph 状态机拓扑。"""
    graph = StateGraph(AgentState)

    graph.add_node("planner", planner_node)
    graph.add_node("approval_gate", approval_gate_node)
    graph.add_node("coder", coder_node)
    graph.add_node("verifier", verifier_node)
    graph.add_node("diagnoser", diagnoser_node)
    graph.add_node("reporter", reporter_node)
    graph.add_node("escalation", escalation_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "approval_gate")
    graph.add_conditional_edges(
        "approval_gate",
        _route_after_approval,
        {
            "coder": "coder",
            "planner": "planner",
            END: END,
        },
    )
    graph.add_edge("coder", "verifier")
    graph.add_conditional_edges(
        "verifier",
        _route_after_verify,
        {
            "reporter": "reporter",
            "diagnoser": "diagnoser",
            "escalation": "escalation",
        },
    )
    graph.add_edge("diagnoser", "coder")
    graph.add_edge("reporter", END)
    graph.add_edge("escalation", END)
    return graph


@asynccontextmanager
async def open_checkpointer(settings: Settings | None = None) -> AsyncIterator[Any]:
    """根据配置打开 SQLite 或 PostgreSQL 异步 Checkpointer。"""
    cfg = settings or get_settings()
    if cfg.checkpoint_backend == "postgres":
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
        except ImportError as exc:
            raise RuntimeError(
                "已配置 CHECKPOINT_BACKEND=postgres，请先安装可选依赖：uv sync --extra postgres"
            ) from exc

        async with AsyncPostgresSaver.from_conn_string(cfg.postgres_dsn) as checkpointer:
            await checkpointer.setup()
            yield checkpointer
            return

    sqlite_path = str(cfg.sqlite_path)
    async with AsyncSqliteSaver.from_conn_string(sqlite_path) as checkpointer:
        yield checkpointer


def _extract_pending_interrupt(snapshot: Any) -> dict[str, Any] | None:
    """从 LangGraph StateSnapshot 中提取处于挂起状态的 interrupt() 载荷。"""
    tasks = getattr(snapshot, "tasks", None) or ()
    for task in tasks:
        interrupts = getattr(task, "interrupts", None) or ()
        if interrupts:
            val = getattr(interrupts[0], "value", None)
            if isinstance(val, dict):
                return val
            return {"payload": val}
    return None


def snapshot_to_status_response(thread_id: str, snapshot: Any) -> TaskStatusResponse:
    """将 LangGraph 持久化 StateSnapshot 映射为强类型 TaskStatusResponse。"""
    values: dict[str, Any] = dict(getattr(snapshot, "values", {}) or {})
    pending_interrupt = _extract_pending_interrupt(snapshot)

    raw_metrics = values.get("metrics") or []
    metrics = [NodeMetric.model_validate(m) for m in raw_metrics]
    total_tokens = sum(m.total_tokens for m in metrics)
    total_duration_ms = sum(m.duration_ms for m in metrics)
    estimated_cost = round(sum(m.estimated_cost_usd for m in metrics), 6)

    status = str(values.get("status", "running"))
    if pending_interrupt is not None:
        status = "waiting_approval"

    plan_data = values.get("plan")
    verify_data = values.get("verification")
    diag_data = values.get("diagnosis")

    return TaskStatusResponse(
        thread_id=thread_id,
        status=status,  # type: ignore[arg-type]
        requirement=str(values.get("requirement", "")),
        plan=TaskPlan.model_validate(plan_data) if plan_data else None,
        revision_count=int(values.get("revision_count", 0)),
        retry_count=int(values.get("retry_count", 0)),
        max_retries=int(values.get("max_retries", get_settings().max_retries)),
        pending_interrupt=pending_interrupt,
        verification=VerificationReport.model_validate(verify_data) if verify_data else None,
        diagnosis=DiagnosisResult.model_validate(diag_data) if diag_data else None,
        git_diff=str(values.get("git_diff", "")),
        final_report=str(values.get("final_report", "")),
        metrics=metrics,
        total_tokens=total_tokens,
        total_duration_ms=total_duration_ms,
        estimated_cost_usd=estimated_cost,
        history_logs=list(values.get("history_logs") or []),
    )


class DevGuardRunner:
    """面向 FastAPI、CLI 与评测脚本的统一 LangGraph 任务编排执行器。"""

    def __init__(
        self,
        settings: Settings | None = None,
        workspace_root: Path | None = None,
        metrics_store: MetricsStore | None = None,
    ):
        self.settings = settings or get_settings()
        self.workspace_root = (workspace_root or self.settings.workspace_dir).resolve()
        self.metrics_store = metrics_store or MetricsStore(settings=self.settings)

    def _sync_metrics(self, status_resp: TaskStatusResponse) -> None:
        self.metrics_store.upsert_run(
            thread_id=status_resp.thread_id,
            requirement=status_resp.requirement,
            status=status_resp.status,
            retry_count=status_resp.retry_count,
            revision_count=status_resp.revision_count,
            total_tokens=status_resp.total_tokens,
            total_duration_ms=status_resp.total_duration_ms,
            estimated_cost_usd=status_resp.estimated_cost_usd,
        )

    async def start_task(
        self,
        requirement: str,
        thread_id: str | None = None,
        max_retries: int | None = None,
        reset_sandbox: bool = False,
    ) -> TaskStatusResponse:
        """同步等待式启动任务，直至到达 interrupt() 人工审批点或结束。"""
        tid = thread_id or f"task-{uuid.uuid4().hex[:8]}"
        if reset_sandbox:
            WorkspaceGuard(workspace_root=self.workspace_root, settings=self.settings).reset_workspace()

        initial_state: AgentState = {
            "thread_id": tid,
            "requirement": requirement,
            "max_retries": max_retries or self.settings.max_retries,
            "workspace_dir": str(self.workspace_root),
            "revision_count": 0,
            "retry_count": 0,
            "human_action": "",
            "human_feedback": "",
            "status": "running",
            "git_diff": "",
            "final_report": "",
            "metrics": [],
            "history_logs": [f"[System] 创建研发任务 {tid}（持久化后端：{self.settings.checkpoint_backend}）"],
        }
        config = {"configurable": {"thread_id": tid}}

        async with open_checkpointer(self.settings) as checkpointer:
            compiled = build_state_graph().compile(checkpointer=checkpointer)
            await compiled.ainvoke(initial_state, config=config)
            snapshot = await compiled.aget_state(config)

        resp = snapshot_to_status_response(tid, snapshot)
        self._sync_metrics(resp)
        return resp

    async def resume_task(
        self,
        thread_id: str,
        decision: HumanDecision,
    ) -> TaskStatusResponse:
        """注入人工审批决策，从 Checkpointer 持久化快照精准恢复状态机执行。"""
        config = {"configurable": {"thread_id": thread_id}}
        command = Command(resume=decision.model_dump())

        async with open_checkpointer(self.settings) as checkpointer:
            compiled = build_state_graph().compile(checkpointer=checkpointer)
            existing = await compiled.aget_state(config)
            if not existing or not getattr(existing, "values", None):
                raise KeyError(f"未找到 thread_id={thread_id} 的持久化任务状态")
            await compiled.ainvoke(command, config=config)
            snapshot = await compiled.aget_state(config)

        resp = snapshot_to_status_response(thread_id, snapshot)
        self._sync_metrics(resp)
        return resp

    async def get_task_status(self, thread_id: str) -> TaskStatusResponse:
        """从 Checkpointer 读取指定线程的持久化状态快照（支持进程重启后恢复查询）。"""
        config = {"configurable": {"thread_id": thread_id}}
        async with open_checkpointer(self.settings) as checkpointer:
            compiled = build_state_graph().compile(checkpointer=checkpointer)
            snapshot = await compiled.aget_state(config)

        if not snapshot or not getattr(snapshot, "values", None):
            raise KeyError(f"未找到 thread_id={thread_id} 的任务记录")
        return snapshot_to_status_response(thread_id, snapshot)

    async def stream_task_start(
        self,
        requirement: str,
        thread_id: str | None = None,
        max_retries: int | None = None,
        reset_sandbox: bool = False,
    ) -> AsyncIterator[dict[str, Any]]:
        """流式启动任务并持续 yield SSE 结构化事件（供 Web 演示台与外部平台订阅）。"""
        tid = thread_id or f"task-{uuid.uuid4().hex[:8]}"
        if reset_sandbox:
            WorkspaceGuard(workspace_root=self.workspace_root, settings=self.settings).reset_workspace()

        initial_state: AgentState = {
            "thread_id": tid,
            "requirement": requirement,
            "max_retries": max_retries or self.settings.max_retries,
            "workspace_dir": str(self.workspace_root),
            "revision_count": 0,
            "retry_count": 0,
            "human_action": "",
            "human_feedback": "",
            "status": "running",
            "git_diff": "",
            "final_report": "",
            "metrics": [],
            "history_logs": [f"[System] 创建研发任务 {tid}（持久化后端：{self.settings.checkpoint_backend}）"],
        }
        config = {"configurable": {"thread_id": tid}}

        yield {"event": "task_started", "data": {"thread_id": tid, "requirement": requirement}}

        async with open_checkpointer(self.settings) as checkpointer:
            compiled = build_state_graph().compile(checkpointer=checkpointer)
            async for chunk in compiled.astream(initial_state, config=config, stream_mode="updates"):
                for node_name, update in chunk.items():
                    yield {
                        "event": "node_update",
                        "data": {
                            "thread_id": tid,
                            "node": node_name,
                            "update": _serialize_stream_update(update),
                        },
                    }
            snapshot = await compiled.aget_state(config)

        resp = snapshot_to_status_response(tid, snapshot)
        self._sync_metrics(resp)
        event_name = "waiting_approval" if resp.status == "waiting_approval" else "task_finished"
        yield {"event": event_name, "data": resp.model_dump()}

    async def stream_task_resume(
        self,
        thread_id: str,
        decision: HumanDecision,
    ) -> AsyncIterator[dict[str, Any]]:
        """流式注入人工审批决策并实时推送后续编码、验证、自愈及交付事件。"""
        config = {"configurable": {"thread_id": thread_id}}
        command = Command(resume=decision.model_dump())

        yield {
            "event": "task_resumed",
            "data": {"thread_id": thread_id, "decision": decision.model_dump()},
        }

        async with open_checkpointer(self.settings) as checkpointer:
            compiled = build_state_graph().compile(checkpointer=checkpointer)
            existing = await compiled.aget_state(config)
            if not existing or not getattr(existing, "values", None):
                raise KeyError(f"未找到 thread_id={thread_id} 的持久化任务状态")

            async for chunk in compiled.astream(command, config=config, stream_mode="updates"):
                for node_name, update in chunk.items():
                    yield {
                        "event": "node_update",
                        "data": {
                            "thread_id": thread_id,
                            "node": node_name,
                            "update": _serialize_stream_update(update),
                        },
                    }
            snapshot = await compiled.aget_state(config)

        resp = snapshot_to_status_response(thread_id, snapshot)
        self._sync_metrics(resp)
        event_name = "waiting_approval" if resp.status == "waiting_approval" else "task_finished"
        yield {"event": event_name, "data": resp.model_dump()}


def _serialize_stream_update(update: Any) -> Any:
    """确保 LangGraph astream 产生的增量块（含 Interrupt 对象）可安全 JSON 序列化。"""
    if isinstance(update, dict):
        return {k: _serialize_stream_update(v) for k, v in update.items()}
    if isinstance(update, (list, tuple)):
        return [_serialize_stream_update(v) for v in update]
    if hasattr(update, "value"):
        return {"interrupt_value": _serialize_stream_update(update.value)}
    if hasattr(update, "model_dump"):
        return update.model_dump()
    return update
