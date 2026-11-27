"""LangGraph 状态机全局 State 定义。

所有状态字段均保持 JSON 可序列化，确保在 SqliteSaver / PostgresSaver
跨进程持久化与 interrupt() 挂起恢复时零序列化隐患。
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    """DevGuard-Agent 状态机上下文契约。"""

    # 任务输入与元信息
    thread_id: str
    requirement: str
    max_retries: int
    workspace_dir: str

    # 规划与人工审批控制
    plan: dict[str, Any] | None
    revision_count: int
    human_action: str  # "approve" | "revise" | "abort" | ""
    human_feedback: str
    reviewer: str

    # 编码、沙箱验证与诊断自愈闭环
    retry_count: int
    execution_summary: dict[str, Any] | None
    verification: dict[str, Any] | None
    diagnosis: dict[str, Any] | None

    # 交付物与最终状态
    status: str  # running | waiting_approval | completed | escalated | aborted | failed
    git_diff: str
    final_report: str

    # 累积型审计日志与节点级可观测指标（利用 LangGraph Reducer 自动归并）
    metrics: Annotated[list[dict[str, Any]], operator.add]
    history_logs: Annotated[list[str], operator.add]

