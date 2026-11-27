"""核心业务模型与 API 契约定义（Pydantic V2）。

所有大模型结构化输出与 FastAPI 请求/响应均通过此处的强类型 Schema 进行约束，
确保跨节点上下文传递的确定性与 OpenAPI 在线文档的可读性。
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class TaskPlan(BaseModel):
    """Planner（架构规划节点）输出的结构化实施方案。"""

    summary: str = Field(description="需求理解与目标摘要（简明扼要说明要解决什么问题）")
    affected_files: list[str] = Field(
        default_factory=list,
        description="拟修改或新增的相对文件路径列表（限定在沙箱仓库内）",
    )
    implementation_steps: list[str] = Field(
        default_factory=list,
        description="有序、可执行的开发与改动步骤清单",
    )
    test_strategy: list[str] = Field(
        default_factory=list,
        description="拟补充或运行的单元测试及边界校验策略",
    )
    risk_level: Literal["low", "medium", "high"] = Field(
        default="medium",
        description="本次改动的风险等级评估",
    )
    risk_notes: str = Field(
        default="",
        description="潜在边界风险、精度问题或兼容性注意事项",
    )


class ExecutionSummary(BaseModel):
    """Coder（代码执行节点）单轮执行后的结构化汇总。"""

    modified_files: list[str] = Field(
        default_factory=list,
        description="本轮实际修改或写入的文件路径列表",
    )
    change_summary: str = Field(
        default="",
        description="本次代码修改的关键点摘要",
    )
    tool_calls_count: int = Field(
        default=0,
        ge=0,
        description="本轮编码共发起的工具调用次数",
    )


class VerificationReport(BaseModel):
    """Verifier（沙箱验证节点）执行单元测试与语法检查后的确定性报告。"""

    passed: bool = Field(description="全部单元测试与语法检查是否通过")
    exit_code: int = Field(description="pytest 进程退出码（0 表示全部通过）")
    command: str = Field(default="pytest -q", description="实际执行的验证命令")
    total_tests: int = Field(default=0, ge=0, description="执行到的测试用例总数")
    passed_tests: int = Field(default=0, ge=0, description="通过的测试用例数")
    failed_tests: int = Field(default=0, ge=0, description="失败或报错的测试用例数")
    duration_ms: int = Field(default=0, ge=0, description="沙箱验证耗时（毫秒）")
    output_excerpt: str = Field(
        default="",
        description="截断后的关键测试输出与 Traceback（控制上下文体积）",
    )


class DiagnosisResult(BaseModel):
    """Diagnoser（根因诊断节点）在测试失败时输出的结构化修复指令。"""

    root_cause: str = Field(description="导致单元测试失败的直接与根本原因分析")
    target_files: list[str] = Field(
        default_factory=list,
        description="需要重点定位并修改的文件路径",
    )
    fix_instructions: list[str] = Field(
        default_factory=list,
        description="下一轮 Coder 必须执行的精确修复动作清单",
    )


class HumanDecision(BaseModel):
    """人工审批节点的恢复决策载体（通过 LangGraph Command(resume=...) 注入）。"""

    action: Literal["approve", "revise", "abort"] = Field(
        description="审批动作：approve（批准实施）、revise（打回重规划）、abort（终止任务）"
    )
    comment: str = Field(
        default="",
        description="审批意见或追加的确定性业务约束（如：封顶改为 40%、金额必须使用 Decimal）",
    )
    reviewer: str = Field(
        default="TechLead",
        description="审批人标识",
    )


class NodeMetric(BaseModel):
    """单个状态机节点的运行可观测指标。"""

    node: str = Field(description="LangGraph 节点名称")
    duration_ms: int = Field(default=0, ge=0, description="节点执行耗时（毫秒）")
    prompt_tokens: int = Field(default=0, ge=0, description="输入 Token 消耗")
    completion_tokens: int = Field(default=0, ge=0, description="输出 Token 消耗")
    total_tokens: int = Field(default=0, ge=0, description="总 Token 消耗")
    estimated_cost_usd: float = Field(default=0.0, ge=0.0, description="估算费用（美元）")
    status: str = Field(default="ok", description="节点执行状态")
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat(),
        description="记录时间戳（UTC ISO-8601）",
    )


class TaskCreateRequest(BaseModel):
    """创建研发智能体任务的请求体（支持外部 .NET / Web 平台调用）。"""

    requirement: str = Field(
        ...,
        min_length=5,
        description="研发需求描述或线上缺陷工单内容",
        examples=[
            "为订单折扣引擎新增阶梯满减与 VIP 折扣叠加规则，总优惠封顶 50%，并补充边界单元测试。"
        ],
    )
    thread_id: str | None = Field(
        default=None,
        description="可选的会话线程 ID（不传则由服务端自动生成，可用于幂等与断点恢复）",
    )
    max_retries: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="可选覆盖最大测试自愈重试次数（默认读取全局配置）",
    )
    reset_sandbox: bool = Field(
        default=False,
        description="启动任务前是否重置沙箱仓库到干净基线（适合演示前一键清理）",
    )


class TaskStatusResponse(BaseModel):
    """查询任务持久化状态与待审批载荷的响应体。"""

    thread_id: str = Field(description="任务唯一线程 ID")
    status: Literal[
        "running",
        "waiting_approval",
        "completed",
        "escalated",
        "aborted",
        "failed",
    ] = Field(description="当前任务生命周期状态")
    requirement: str = Field(default="", description="原始需求描述")
    plan: TaskPlan | None = Field(default=None, description="当前最新实施方案")
    revision_count: int = Field(default=0, description="方案被人工打回修订的次数")
    retry_count: int = Field(default=0, description="测试失败后触发自动修复的次数")
    max_retries: int = Field(default=3, description="允许的最大自愈重试次数")
    pending_interrupt: dict[str, Any] | None = Field(
        default=None,
        description="当状态为 waiting_approval 时，LangGraph interrupt() 抛出的待审批数据",
    )
    verification: VerificationReport | None = Field(
        default=None,
        description="最近一次沙箱测试验证结果",
    )
    diagnosis: DiagnosisResult | None = Field(
        default=None,
        description="最近一次失败根因诊断结果",
    )
    git_diff: str = Field(default="", description="沙箱仓库当前产生的标准 Git Diff")
    final_report: str = Field(default="", description="最终交付 PR 摘要或熔断说明")
    metrics: list[NodeMetric] = Field(
        default_factory=list,
        description="按执行顺序记录的各节点耗时与 Token 明细",
    )
    total_tokens: int = Field(default=0, description="任务累计消耗 Token 总数")
    total_duration_ms: int = Field(default=0, description="任务累计耗时（毫秒）")
    estimated_cost_usd: float = Field(default=0.0, description="任务估算成本（美元）")
    history_logs: list[str] = Field(
        default_factory=list,
        description="状态机关键事件审计轨迹",
    )


class TaskRunRecord(BaseModel):
    """持久化在指标库中的任务历史摘要记录。"""

    thread_id: str = Field(description="任务线程 ID")
    requirement: str = Field(description="需求摘要")
    status: str = Field(description="最终或当前状态")
    retry_count: int = Field(default=0, description="自愈重试次数")
    revision_count: int = Field(default=0, description="人工打回修订次数")
    total_tokens: int = Field(default=0, description="总 Token 消耗")
    total_duration_ms: int = Field(default=0, description="总执行耗时（毫秒）")
    estimated_cost_usd: float = Field(default=0.0, description="估算费用（美元）")
    created_at: str = Field(description="创建时间")
    updated_at: str = Field(description="最后更新时间")


class MetricsSummaryResponse(BaseModel):
    """全局可观测性与评测汇总面板响应体。"""

    total_runs: int = Field(default=0, description="累计执行任务数")
    completed_runs: int = Field(default=0, description="成功交付任务数")
    first_pass_runs: int = Field(default=0, description="零重试一次通过任务数")
    self_healed_runs: int = Field(default=0, description="经失败自愈后通过任务数")
    escalated_or_failed_runs: int = Field(default=0, description="熔断或异常任务数")
    aborted_runs: int = Field(default=0, description="人工终止任务数")
    success_rate: float = Field(default=0.0, description="最终交付成功率（百分比）")
    first_pass_rate: float = Field(default=0.0, description="首次通过率（百分比）")
    avg_duration_ms: float = Field(default=0.0, description="平均耗时（毫秒）")
    total_tokens: int = Field(default=0, description="累计总 Token 消耗")
    total_estimated_cost_usd: float = Field(default=0.0, description="累计估算成本（美元）")
    recent_runs: list[TaskRunRecord] = Field(
        default_factory=list,
        description="最近任务运行记录列表",
    )


class PresetScenario(BaseModel):
    """内置一键演示业务场景定义。"""

    id: str = Field(description="场景唯一 ID")
    title: str = Field(description="场景标题")
    category: Literal["feature", "bugfix"] = Field(description="场景类型：新需求或缺陷修复")
    requirement: str = Field(description="预置需求或工单文本")
    suggested_revise_comment: str = Field(
        description="演示人工打回时可直接填入的架构师修改意见示例"
    )
