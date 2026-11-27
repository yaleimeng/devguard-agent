"""LangGraph 核心状态机节点实现。

包含 6 个职责解耦的节点：
1. planner_node      : 读取仓库上下文，通过 LCEL + Pydantic 输出结构化实施方案
2. approval_gate_node: 调用 LangGraph 原生 interrupt() 持久化挂起，等待人工审批/打回/终止
3. coder_node        : 基于 MCP / 安全工具进行 Tool Calling，修改代码与单测
4. verifier_node     : 在受限沙箱执行 pytest，输出确定性验证报告
5. diagnoser_node    : 测试失败时解析 Traceback 定位根因并生成精确修复指令
6. reporter_node / escalation_node: 生成交付 PR 摘要或熔断转人工报告
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate
from langgraph.types import interrupt

from src.config import Settings, get_settings
from src.graph.llm import (
    create_chat_model,
    estimate_cost_usd,
    extract_token_usage,
    invoke_structured_chain,
)
from src.graph.state import AgentState
from src.mcp_server.guardrails import WorkspaceGuard
from src.mcp_server.tool_provider import load_coding_tools
from src.schemas import (
    DiagnosisResult,
    ExecutionSummary,
    NodeMetric,
    TaskPlan,
    VerificationReport,
)

logger = logging.getLogger(__name__)


def _workspace_guard(state: AgentState, settings: Settings) -> WorkspaceGuard:
    ws = state.get("workspace_dir")
    return WorkspaceGuard(workspace_root=Path(ws) if ws else None, settings=settings)


def _make_metric(
    node: str,
    started_at: float,
    usage: tuple[int, int, int],
    settings: Settings,
    status: str = "ok",
) -> dict[str, Any]:
    prompt_t, comp_t, total_t = usage
    return NodeMetric(
        node=node,
        duration_ms=int((time.perf_counter() - started_at) * 1000),
        prompt_tokens=prompt_t,
        completion_tokens=comp_t,
        total_tokens=total_t,
        estimated_cost_usd=estimate_cost_usd(prompt_t, comp_t, settings),
        status=status,
    ).model_dump()


def _collect_repo_snapshot(guard: WorkspaceGuard) -> str:
    """收集受限仓库的文件清单与核心源码快照，作为 Planner 上下文。"""
    files = guard.list_files()
    sections = [f"仓库文件列表：{json.dumps(files, ensure_ascii=False)}"]
    for rel in files:
        if rel.endswith(".py"):
            sections.append(guard.read_file_lines(rel, start_line=1, end_line=200))
    return "\n\n".join(sections)


# ==============================================================================
# 离线演练 Mock 辅助逻辑（MOCK_MODE=true 时仍真实操作沙箱并运行真实 pytest）
# ==============================================================================

def _mock_generate_plan(requirement: str, feedback: str, revision_count: int) -> TaskPlan:
    is_bugfix = ("ZeroDivisionError" in requirement) or ("除零" in requirement)
    cap_pct = "40%" if ("40%" in feedback or "0.4" in feedback) else "50%"

    if is_bugfix:
        steps = [
            "在 pricing/discount_engine.py 的 calculate_unit_average_price 中增加 total_qty == 0 判空，返回 Decimal('0.00')",
            "在 calculate_order_price 中校验 coupon_discount_rate 处于 [0, 1]，非法时抛出 ValueError",
            "对 total_discount 增加不大于 subtotal 的兜底截断，确保 final_amount >= Decimal('0.00')",
            "在 tests/test_discount_engine.py 中新增除零边界、非法优惠券与兜底截断回归测试",
        ]
        if feedback:
            steps.append(f"【人工审批修订要求】{feedback}")
        return TaskPlan(
            summary="修复件均价除零崩溃与优惠券越界导致负实付金额的生产缺陷",
            affected_files=["pricing/discount_engine.py", "tests/test_discount_engine.py"],
            implementation_steps=steps,
            test_strategy=[
                "空商品列表与 0 数量商品调用 calculate_unit_average_price 应返回 Decimal('0.00')",
                "coupon_discount_rate 为负数或大于 1.0 时抛出 ValueError",
                "高额叠加折扣下验证 final_amount == Decimal('0.00') 且 total_discount == subtotal",
            ],
            risk_level="low",
            risk_notes="需保证现有 4 条基线用例行为 100% 兼容，所有金额保持 Decimal 两位小数精度。",
        )

    steps = [
        "在 pricing/discount_engine.py 中新增阶梯满减计算：满 500 减 60，满 200 减 20（取最高档）",
        f"汇总阶梯满减、会员折扣与优惠券折扣，按原价小计 {cap_pct} 施加总优惠封顶保护并记录 'discount_cap_applied'",
        f"在 tests/test_discount_engine.py 中补充满 200、满 500 及叠加封顶（{cap_pct}）的边界单元测试",
    ]
    if feedback:
        steps.append(f"【人工审批修订要求（第 {revision_count} 次修订）】{feedback}")
    return TaskPlan(
        summary=f"新增阶梯满减规则并实现总优惠 {cap_pct} 封顶保护（保持 Decimal 精度）",
        affected_files=["pricing/discount_engine.py", "tests/test_discount_engine.py"],
        implementation_steps=steps,
        test_strategy=[
            "验证普通订单满 200 减 20、满 500 减 60 的阶梯满减精确生效",
            f"验证 SVIP + 满 500 + 高比例优惠券叠加时总优惠精确封顶在 {cap_pct}",
            "全量运行 pytest 确认既有基线用例零回归",
        ],
        risk_level="medium",
        risk_notes="多规则叠加时需注意 Decimal 四舍五入精度，以及 applied_rules 标签一致性。",
    )


def _mock_apply_code_changes(
    guard: WorkspaceGuard,
    requirement: str,
    plan: dict[str, Any],
    feedback: str,
    retry_count: int,
) -> ExecutionSummary:
    """在 Mock 模式下真实写入沙箱代码。

    为了完整演示“测试失败 → 根因诊断 → 自动修复”的自愈闭环：
    - 第 0 轮（首次编码）会故意留下一处典型细节 Bug，使真实 pytest 失败；
    - 第 1 轮（自愈修复）根据 Diagnoser 诊断精确修正，使真实 pytest 全部通过。
    """
    is_bugfix = ("ZeroDivisionError" in requirement) or ("除零" in requirement)
    plan_text = json.dumps(plan, ensure_ascii=False)
    cap_rate = "0.40" if ("40%" in feedback or "40%" in plan_text or "0.4" in feedback) else "0.50"

    if is_bugfix:
        # 第 0 轮故意漏掉 total_discount 与 subtotal 对齐，触发断言失败演示自愈
        align_discount_code = (
            "    if total_discount > subtotal:\n        total_discount = subtotal\n"
            if retry_count >= 1
            else ""
        )
        engine_code = f'''"""企业订单折扣与结算规则引擎（已由 DevGuard-Agent 修复边界缺陷）。"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from .models import OrderContext, PricingResult

TWO_PLACES = Decimal("0.01")


def _quantize(amount: Decimal) -> Decimal:
    """金额统一按四舍五入保留两位小数。"""
    return amount.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def calculate_subtotal(order: OrderContext) -> Decimal:
    """计算订单商品原价小计。"""
    total = Decimal("0")
    for item in order.items:
        if item.unit_price < 0 or item.quantity < 0:
            raise ValueError(f"商品 {{item.sku}} 的单价与数量不能为负数")
        total += item.unit_price * Decimal(item.quantity)
    return _quantize(total)


def calculate_unit_average_price(order: OrderContext) -> Decimal:
    """计算订单商品件均价，空订单或总数量为 0 时安全返回 Decimal('0.00')。"""
    subtotal = calculate_subtotal(order)
    total_qty = sum(item.quantity for item in order.items)
    if total_qty == 0:
        return Decimal("0.00")
    return _quantize(subtotal / Decimal(total_qty))


def calculate_order_price(order: OrderContext) -> PricingResult:
    """执行订单结算并应用折扣规则（带非法优惠券校验与非负实付保护）。"""
    if order.coupon_discount_rate < Decimal("0") or order.coupon_discount_rate > Decimal("1"):
        raise ValueError("coupon_discount_rate 必须位于 [0, 1] 区间内")

    subtotal = calculate_subtotal(order)
    applied_rules: list[str] = []
    total_discount = Decimal("0")

    if order.member_tier == "vip":
        total_discount += _quantize(subtotal * Decimal("0.05"))
        applied_rules.append("member_vip_5pct")
    elif order.member_tier == "svip":
        total_discount += _quantize(subtotal * Decimal("0.10"))
        applied_rules.append("member_svip_10pct")

    if order.coupon_discount_rate > 0:
        total_discount += _quantize(subtotal * order.coupon_discount_rate)
        applied_rules.append(f"coupon_{{order.coupon_code or 'rate'}}")

{align_discount_code}    final_amount = _quantize(max(Decimal("0.00"), subtotal - total_discount))
    return PricingResult(
        order_id=order.order_id,
        subtotal=subtotal,
        total_discount=_quantize(total_discount),
        final_amount=final_amount,
        applied_rules=applied_rules,
    )
'''
        test_code = '''"""订单折扣与结算规则引擎单元测试（含缺陷回归用例）。"""

from __future__ import annotations

from decimal import Decimal

import pytest

from pricing.discount_engine import (
    calculate_order_price,
    calculate_subtotal,
    calculate_unit_average_price,
)
from pricing.models import OrderContext, OrderItem


def test_normal_order_without_discount() -> None:
    order = OrderContext(
        order_id="ORD-001",
        items=[
            OrderItem(sku="SKU-A", unit_price=Decimal("100.00"), quantity=2),
            OrderItem(sku="SKU-B", unit_price=Decimal("50.50"), quantity=1),
        ],
        member_tier="normal",
    )
    result = calculate_order_price(order)
    assert result.subtotal == Decimal("250.50")
    assert result.total_discount == Decimal("0.00")
    assert result.final_amount == Decimal("250.50")
    assert result.applied_rules == []


def test_vip_member_discount() -> None:
    order = OrderContext(
        order_id="ORD-002",
        items=[OrderItem(sku="SKU-A", unit_price=Decimal("200.00"), quantity=1)],
        member_tier="vip",
    )
    result = calculate_order_price(order)
    assert result.subtotal == Decimal("200.00")
    assert result.total_discount == Decimal("10.00")
    assert result.final_amount == Decimal("190.00")
    assert "member_vip_5pct" in result.applied_rules


def test_negative_price_raises_error() -> None:
    order = OrderContext(
        order_id="ORD-003",
        items=[OrderItem(sku="SKU-ERR", unit_price=Decimal("-10.00"), quantity=1)],
    )
    with pytest.raises(ValueError):
        calculate_subtotal(order)


def test_unit_average_price_normal() -> None:
    order = OrderContext(
        order_id="ORD-004",
        items=[
            OrderItem(sku="SKU-A", unit_price=Decimal("100.00"), quantity=2),
            OrderItem(sku="SKU-B", unit_price=Decimal("40.00"), quantity=1),
        ],
    )
    assert calculate_unit_average_price(order) == Decimal("80.00")


def test_unit_average_price_empty_or_zero_qty() -> None:
    empty_order = OrderContext(order_id="ORD-EMPTY", items=[])
    zero_qty_order = OrderContext(
        order_id="ORD-ZERO",
        items=[OrderItem(sku="SKU-Z", unit_price=Decimal("99.00"), quantity=0)],
    )
    assert calculate_unit_average_price(empty_order) == Decimal("0.00")
    assert calculate_unit_average_price(zero_qty_order) == Decimal("0.00")


def test_invalid_coupon_rate_raises_value_error() -> None:
    order = OrderContext(
        order_id="ORD-BAD-COUPON",
        items=[OrderItem(sku="SKU-A", unit_price=Decimal("100.00"), quantity=1)],
        coupon_discount_rate=Decimal("1.20"),
    )
    with pytest.raises(ValueError):
        calculate_order_price(order)


def test_stacked_discount_floor_zero_and_consistent_total() -> None:
    order = OrderContext(
        order_id="ORD-FLOOR",
        items=[OrderItem(sku="SKU-A", unit_price=Decimal("100.00"), quantity=1)],
        member_tier="svip",
        coupon_code="SUPER95",
        coupon_discount_rate=Decimal("0.95"),
    )
    result = calculate_order_price(order)
    assert result.final_amount == Decimal("0.00")
    assert result.total_discount == result.subtotal
'''
    else:
        # 新需求场景：第 0 轮故意漏写 applied_rules.append("discount_cap_applied") 触发自愈演示
        cap_tag_line = (
            '        applied_rules.append("discount_cap_applied")\n'
            if retry_count >= 1
            else ""
        )
        engine_code = f'''"""企业订单折扣与结算规则引擎（已新增阶梯满减与总优惠封顶策略）。"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP

from .models import OrderContext, PricingResult

TWO_PLACES = Decimal("0.01")
MAX_DISCOUNT_CAP_RATE = Decimal("{cap_rate}")


def _quantize(amount: Decimal) -> Decimal:
    """金额统一按四舍五入保留两位小数。"""
    return amount.quantize(TWO_PLACES, rounding=ROUND_HALF_UP)


def calculate_subtotal(order: OrderContext) -> Decimal:
    """计算订单商品原价小计。"""
    total = Decimal("0")
    for item in order.items:
        if item.unit_price < 0 or item.quantity < 0:
            raise ValueError(f"商品 {{item.sku}} 的单价与数量不能为负数")
        total += item.unit_price * Decimal(item.quantity)
    return _quantize(total)


def calculate_unit_average_price(order: OrderContext) -> Decimal:
    """计算订单商品件均价。"""
    subtotal = calculate_subtotal(order)
    total_qty = sum(item.quantity for item in order.items)
    if total_qty == 0:
        return Decimal("0.00")
    return _quantize(subtotal / Decimal(total_qty))


def calculate_order_price(order: OrderContext) -> PricingResult:
    """执行订单结算并应用阶梯满减、会员折扣、优惠券及总优惠封顶规则。"""
    subtotal = calculate_subtotal(order)
    applied_rules: list[str] = []
    total_discount = Decimal("0")

    # 1. 阶梯满减（取最高生效档位）
    if subtotal >= Decimal("500.00"):
        total_discount += Decimal("60.00")
        applied_rules.append("tiered_full_500_minus_60")
    elif subtotal >= Decimal("200.00"):
        total_discount += Decimal("20.00")
        applied_rules.append("tiered_full_200_minus_20")

    # 2. 会员折扣
    if order.member_tier == "vip":
        total_discount += _quantize(subtotal * Decimal("0.05"))
        applied_rules.append("member_vip_5pct")
    elif order.member_tier == "svip":
        total_discount += _quantize(subtotal * Decimal("0.10"))
        applied_rules.append("member_svip_10pct")

    # 3. 优惠券比例折扣
    if order.coupon_discount_rate > 0:
        total_discount += _quantize(subtotal * order.coupon_discount_rate)
        applied_rules.append(f"coupon_{{order.coupon_code or 'rate'}}")

    # 4. 总优惠封顶保护
    cap_amount = _quantize(subtotal * MAX_DISCOUNT_CAP_RATE)
    if total_discount > cap_amount:
        total_discount = cap_amount
{cap_tag_line}
    final_amount = _quantize(subtotal - total_discount)
    return PricingResult(
        order_id=order.order_id,
        subtotal=subtotal,
        total_discount=_quantize(total_discount),
        final_amount=final_amount,
        applied_rules=applied_rules,
    )
'''
        expected_cap_discount = "200.00" if cap_rate == "0.40" else "250.00"
        expected_cap_final = "300.00" if cap_rate == "0.40" else "250.00"
        test_code = f'''"""订单折扣与结算规则引擎单元测试（含阶梯满减与封顶边界验证）。"""

from __future__ import annotations

from decimal import Decimal

import pytest

from pricing.discount_engine import (
    calculate_order_price,
    calculate_subtotal,
    calculate_unit_average_price,
)
from pricing.models import OrderContext, OrderItem


def test_normal_order_without_discount() -> None:
    """普通用户未达满减门槛时按原价结算。"""
    order = OrderContext(
        order_id="ORD-001",
        items=[OrderItem(sku="SKU-B", unit_price=Decimal("50.50"), quantity=2)],
        member_tier="normal",
    )
    result = calculate_order_price(order)
    assert result.subtotal == Decimal("101.00")
    assert result.total_discount == Decimal("0.00")
    assert result.final_amount == Decimal("101.00")


def test_tiered_200_minus_20_and_vip_stacking() -> None:
    """满 200 减 20 与 VIP 5% 折扣应正确叠加。"""
    order = OrderContext(
        order_id="ORD-002",
        items=[OrderItem(sku="SKU-A", unit_price=Decimal("200.00"), quantity=1)],
        member_tier="vip",
    )
    result = calculate_order_price(order)
    assert result.subtotal == Decimal("200.00")
    assert result.total_discount == Decimal("30.00")
    assert result.final_amount == Decimal("170.00")
    assert "tiered_full_200_minus_20" in result.applied_rules
    assert "member_vip_5pct" in result.applied_rules


def test_negative_price_raises_error() -> None:
    order = OrderContext(
        order_id="ORD-003",
        items=[OrderItem(sku="SKU-ERR", unit_price=Decimal("-10.00"), quantity=1)],
    )
    with pytest.raises(ValueError):
        calculate_subtotal(order)


def test_unit_average_price_normal() -> None:
    order = OrderContext(
        order_id="ORD-004",
        items=[
            OrderItem(sku="SKU-A", unit_price=Decimal("100.00"), quantity=2),
            OrderItem(sku="SKU-B", unit_price=Decimal("40.00"), quantity=1),
        ],
    )
    assert calculate_unit_average_price(order) == Decimal("80.00")


def test_svip_tiered_500_with_coupon_hits_discount_cap() -> None:
    """SVIP 满 500 叠加高比例优惠券时应触发总优惠封顶并打标。"""
    order = OrderContext(
        order_id="ORD-CAP-500",
        items=[OrderItem(sku="SKU-PRO", unit_price=Decimal("250.00"), quantity=2)],
        member_tier="svip",
        coupon_code="VIP40",
        coupon_discount_rate=Decimal("0.40"),
    )
    result = calculate_order_price(order)
    assert result.subtotal == Decimal("500.00")
    assert result.total_discount == Decimal("{expected_cap_discount}")
    assert result.final_amount == Decimal("{expected_cap_final}")
    assert "tiered_full_500_minus_60" in result.applied_rules
    assert "discount_cap_applied" in result.applied_rules
'''

    guard.write_file("pricing/discount_engine.py", engine_code)
    guard.write_file("tests/test_discount_engine.py", test_code)
    return ExecutionSummary(
        modified_files=["pricing/discount_engine.py", "tests/test_discount_engine.py"],
        change_summary=(
            f"第 {retry_count + 1} 轮编码写入完成（Mock 演练模式，真实落盘并通过 AST 校验）"
        ),
        tool_calls_count=2,
    )


# ==============================================================================
# LangGraph 正式节点定义
# ==============================================================================

async def planner_node(state: AgentState) -> dict[str, Any]:
    """节点 1：需求分析与结构化任务拆解（LCEL + Pydantic 契约）。"""
    settings = get_settings()
    started = time.perf_counter()
    guard = _workspace_guard(state, settings)
    requirement = state["requirement"]
    feedback = state.get("human_feedback", "")
    revision_count = int(state.get("revision_count", 0))
    logger.info(
        "[Planner] 开始第 %d 版方案规划 (thread_id=%s, model=%s, thinking=%s)",
        revision_count + 1,
        state.get("thread_id", ""),
        settings.llm_model,
        settings.llm_enable_thinking,
    )

    if settings.mock_mode:
        plan = _mock_generate_plan(requirement, feedback, revision_count)
        usage = (520, 210, 730)
    else:
        repo_snapshot = _collect_repo_snapshot(guard)
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是一位资深 Python 研发架构师。请阅读当前受限代码仓库的源码，"
                    "结合研发需求与人工审批修订意见（如有），输出清晰、可落地的结构化实施方案。\n"
                    "规则要求：\n"
                    "1. 仅允许修改仓库内已有或合理新增的相对路径文件；\n"
                    "2. 严格遵循 Decimal 金额精度、向后兼容与边界单测原则；\n"
                    "3. 请全部使用简体中文填写方案内容。",
                ),
                (
                    "human",
                    "【当前代码仓库快照】\n{repo_snapshot}\n\n"
                    "【研发需求】\n{requirement}\n\n"
                    "【上一轮人工审核修改意见（若为空表示首次规划）】\n{feedback}",
                ),
            ]
        )
        plan, usage = await invoke_structured_chain(
            prompt=prompt,
            schema_cls=TaskPlan,
            variables={
                "repo_snapshot": repo_snapshot,
                "requirement": requirement,
                "feedback": feedback or "无（首次规划）",
            },
            settings=settings,
        )

    log_line = (
        f"[Planner] 完成第 {revision_count + 1} 版实施方案规划："
        f"{plan.summary}（涉及 {len(plan.affected_files)} 个文件，风险等级：{plan.risk_level}）"
    )
    logger.info("%s（耗时 %.2fs）", log_line, time.perf_counter() - started)
    return {
        "plan": plan.model_dump(),
        "status": "waiting_approval",
        "metrics": [_make_metric("planner", started, usage, settings)],
        "history_logs": [log_line],
    }


async def approval_gate_node(state: AgentState) -> dict[str, Any]:
    """节点 2：Human-in-the-Loop 审批卡点。

    调用 LangGraph 原生 interrupt() 挂起当前图执行并将完整快照持久化到 Checkpointer，
    直至外部通过 Command(resume={"action": ..., "comment": ..., "reviewer": ...}) 恢复。
    """
    started = time.perf_counter()
    settings = get_settings()
    payload = {
        "message": "实施方案已生成，请技术负责人审阅并决定是否批准编码执行。",
        "thread_id": state.get("thread_id", ""),
        "revision_count": int(state.get("revision_count", 0)),
        "plan": state.get("plan"),
        "allowed_actions": ["approve", "revise", "abort"],
    }

    # 核心机制：挂起并等待外部恢复输入
    decision = interrupt(payload)

    if isinstance(decision, str):
        action = decision.strip().lower()
        comment = ""
        reviewer = "TechLead"
    elif isinstance(decision, dict):
        action = str(decision.get("action", "approve")).strip().lower()
        comment = str(decision.get("comment", "")).strip()
        reviewer = str(decision.get("reviewer", "TechLead")).strip() or "TechLead"
    else:
        action, comment, reviewer = "approve", "", "TechLead"

    if action not in {"approve", "revise", "abort"}:
        action = "abort"

    revision_count = int(state.get("revision_count", 0))
    if action == "revise":
        revision_count += 1
        log_msg = f"[ApprovalGate] {reviewer} 打回方案要求修订（第 {revision_count} 次）：{comment or '未填写具体意见'}"
        next_status = "running"
    elif action == "abort":
        log_msg = f"[ApprovalGate] {reviewer} 终止了本次研发任务：{comment or '人工取消'}"
        next_status = "aborted"
    else:
        log_msg = f"[ApprovalGate] {reviewer} 批准实施方案进入编码阶段。{(' 附言：' + comment) if comment else ''}"
        next_status = "running"

    prev_feedback = str(state.get("human_feedback", "")).strip()
    if action == "approve" and prev_feedback:
        merged_feedback = f"{prev_feedback}\n（批准附言：{comment}）" if comment else prev_feedback
    else:
        merged_feedback = comment

    return {
        "human_action": action,
        "human_feedback": merged_feedback,
        "reviewer": reviewer,
        "revision_count": revision_count,
        "status": next_status,
        "final_report": f"任务已由 {reviewer} 人工终止。说明：{comment or '无'}" if action == "abort" else "",
        "metrics": [_make_metric("approval_gate", started, (0, 0, 0), settings)],
        "history_logs": [log_msg],
    }


async def coder_node(state: AgentState) -> dict[str, Any]:
    """节点 3：受控代码实现与自愈修复（MCP / 安全工具 Tool Calling 循环）。"""
    settings = get_settings()
    started = time.perf_counter()
    guard = _workspace_guard(state, settings)
    retry_count = int(state.get("retry_count", 0))
    requirement = state["requirement"]
    feedback = state.get("human_feedback", "")
    plan = state.get("plan") or {}
    diagnosis = state.get("diagnosis")
    logger.info(
        "[Coder] 开始第 %d 轮编码实现 (thread_id=%s, transport=%s)",
        retry_count + 1,
        state.get("thread_id", ""),
        settings.tool_transport,
    )

    if settings.mock_mode:
        summary = _mock_apply_code_changes(guard, requirement, plan, feedback, retry_count)
        usage = (980, 460, 1440)
        log_msg = (
            f"[Coder] 第 {retry_count + 1} 轮代码写入完成，"
            f"修改文件：{', '.join(summary.modified_files)}"
        )
        return {
            "execution_summary": summary.model_dump(),
            "status": "running",
            "metrics": [_make_metric("coder", started, usage, settings)],
            "history_logs": [log_msg],
        }

    # 真实大模型 Tool Calling 循环（优先通过标准 MCP Server 加载工具）
    total_prompt = 0
    total_comp = 0
    tool_calls_count = 0
    modified_files: set[str] = set()
    final_summary_text = ""

    async with load_coding_tools(workspace_root=guard.workspace_root, settings=settings) as tools:
        tool_map = {t.name: t for t in tools}
        llm = create_chat_model(settings).bind_tools(tools)

        system_prompt = (
            "你是一位严谨的 Python 高级研发工程师，正在受限沙箱仓库中执行代码修改与测试编写任务。\n"
            "工作规范：\n"
            "1. 先使用 list_repo_files / read_file_lines 确认现有代码与单测结构；\n"
            "2. 使用 edit_file_snippet 或 write_repo_file 实施修改（写入前有自动 AST 校验）；\n"
            "3. 所有财务/价格计算严格使用 Decimal，保持既有对外函数签名兼容；\n"
            "4. 修改完成后简要总结改动的要点并结束工具调用，后续 Verifier 节点会自动运行 pytest 验收。"
        )
        user_sections = [
            f"【原始需求】\n{requirement}",
            f"【已批准的实施方案】\n{json.dumps(plan, ensure_ascii=False, indent=2)}",
        ]
        if feedback:
            user_sections.append(f"【审批人补充要求】\n{feedback}")
        if diagnosis:
            user_sections.append(
                f"【上一轮测试失败的根因诊断与必须执行的修复指令（第 {retry_count} 次自愈）】\n"
                f"{json.dumps(diagnosis, ensure_ascii=False, indent=2)}"
            )

        messages: list[Any] = [
            SystemMessage(content=system_prompt),
            HumanMessage(content="\n\n".join(user_sections)),
        ]

        for _step in range(settings.max_coder_steps):
            ai_msg = await llm.ainvoke(messages)
            p_tok, c_tok, _ = extract_token_usage(ai_msg)
            total_prompt += p_tok
            total_comp += c_tok
            messages.append(ai_msg)

            tool_calls = getattr(ai_msg, "tool_calls", None) or []
            if not tool_calls:
                final_summary_text = (
                    ai_msg.content if isinstance(ai_msg.content, str) else str(ai_msg.content)
                )
                break

            for call in tool_calls:
                tool_name = call.get("name", "")
                tool_args = call.get("args", {}) or {}
                call_id = call.get("id", f"call_{tool_calls_count}")
                tool_calls_count += 1

                if tool_name in {"write_repo_file", "edit_file_snippet"} and "rel_path" in tool_args:
                    modified_files.add(str(tool_args["rel_path"]))

                target_tool = tool_map.get(tool_name)
                if target_tool is None:
                    result_str = f"ERROR: 未知工具 '{tool_name}'"
                else:
                    try:
                        raw_res = await target_tool.ainvoke(tool_args)
                        result_str = (
                            raw_res if isinstance(raw_res, str) else json.dumps(raw_res, ensure_ascii=False)
                        )
                    except Exception as exc:
                        result_str = f"ERROR: 工具 {tool_name} 执行异常：{exc}"

                messages.append(
                    ToolMessage(content=result_str[:6000], tool_call_id=call_id, name=tool_name)
                )

    summary = ExecutionSummary(
        modified_files=sorted(modified_files),
        change_summary=final_summary_text[:500] or "已完成本轮代码与单元测试修改。",
        tool_calls_count=tool_calls_count,
    )
    usage = (total_prompt, total_comp, total_prompt + total_comp)
    log_msg = (
        f"[Coder] 第 {retry_count + 1} 轮编码完成（共 {tool_calls_count} 次工具调用），"
        f"修改文件：{', '.join(summary.modified_files) or '无'}"
    )
    logger.info("%s（耗时 %.2fs）", log_msg, time.perf_counter() - started)
    return {
        "execution_summary": summary.model_dump(),
        "status": "running",
        "metrics": [_make_metric("coder", started, usage, settings)],
        "history_logs": [log_msg],
    }


async def verifier_node(state: AgentState) -> dict[str, Any]:
    """节点 4：确定性沙箱验证（白名单 pytest + 超时控制）。"""
    settings = get_settings()
    started = time.perf_counter()
    guard = _workspace_guard(state, settings)
    logger.info("[Verifier] 开始运行沙箱 pytest 验证 (thread_id=%s)", state.get("thread_id", ""))
    report: VerificationReport = guard.run_pytest("tests")
    diff_text = guard.get_diff()

    verdict = "通过" if report.passed else "失败"
    log_msg = (
        f"[Verifier] 沙箱 pytest 验证{verdict}："
        f"{report.passed_tests}/{report.total_tests} 通过，耗时 {report.duration_ms}ms"
    )
    logger.info("%s", log_msg)
    return {
        "verification": report.model_dump(),
        "git_diff": diff_text,
        "metrics": [
            _make_metric(
                "verifier",
                started,
                (0, 0, 0),
                settings,
                status="ok" if report.passed else "failed",
            )
        ],
        "history_logs": [log_msg],
    }


async def diagnoser_node(state: AgentState) -> dict[str, Any]:
    """节点 5：测试失败根因诊断与自愈指令生成（LCEL + Pydantic）。"""
    settings = get_settings()
    started = time.perf_counter()
    retry_count = int(state.get("retry_count", 0)) + 1
    verification = state.get("verification") or {}
    output_excerpt = str(verification.get("output_excerpt", ""))
    diff_text = state.get("git_diff", "")
    logger.info("[Diagnoser] 开始第 %d 次失败根因诊断 (thread_id=%s)", retry_count, state.get("thread_id", ""))

    if settings.mock_mode:
        if "discount_cap_applied" in output_excerpt:
            diag = DiagnosisResult(
                root_cause="触发总优惠封顶后未将 'discount_cap_applied' 追加到 applied_rules 列表，导致边界断言失败。",
                target_files=["pricing/discount_engine.py"],
                fix_instructions=[
                    "在 calculate_order_price 的封顶分支中追加 applied_rules.append('discount_cap_applied')"
                ],
            )
        else:
            diag = DiagnosisResult(
                root_cause="当总优惠超过商品原价小计时，虽然实付金额兜底为 0.00，但 total_discount 未同步截断等于 subtotal。",
                target_files=["pricing/discount_engine.py"],
                fix_instructions=[
                    "在计算 final_amount 前增加 if total_discount > subtotal: total_discount = subtotal，保证账务平衡"
                ],
            )
        usage = (410, 150, 560)
    else:
        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是 Python 测试与缺陷诊断专家。请根据失败的 pytest Traceback 和当前 Diff，"
                    "精准定位根因并给出下一轮 Coder 可直接执行的修复指令（使用简体中文）。",
                ),
                (
                    "human",
                    "【原始需求】\n{requirement}\n\n"
                    "【当前代码 Diff】\n{diff_text}\n\n"
                    "【pytest 失败日志】\n{output_excerpt}",
                ),
            ]
        )
        diag, usage = await invoke_structured_chain(
            prompt=prompt,
            schema_cls=DiagnosisResult,
            variables={
                "requirement": state.get("requirement", ""),
                "diff_text": diff_text[:6000] or "(无 Diff)",
                "output_excerpt": output_excerpt,
            },
            settings=settings,
        )

    log_msg = f"[Diagnoser] 触发第 {retry_count} 次自愈诊断：{diag.root_cause}"
    logger.info("%s（耗时 %.2fs）", log_msg, time.perf_counter() - started)
    return {
        "diagnosis": diag.model_dump(),
        "retry_count": retry_count,
        "status": "running",
        "metrics": [_make_metric("diagnoser", started, usage, settings)],
        "history_logs": [log_msg],
    }


async def reporter_node(state: AgentState) -> dict[str, Any]:
    """节点 6A：全部验证通过后的交付报告生成。"""
    settings = get_settings()
    started = time.perf_counter()
    plan = state.get("plan") or {}
    verify = state.get("verification") or {}
    retry_count = int(state.get("retry_count", 0))
    revision_count = int(state.get("revision_count", 0))

    report_md = "\n".join(
        [
            "### 交付结果：全部测试通过（Ready for PR）",
            f"- **需求摘要**：{plan.get('summary', state.get('requirement', ''))}",
            f"- **涉及文件**：{', '.join(plan.get('affected_files', [])) or '详见 Diff'}",
            f"- **人工审批修订次数**：{revision_count} 次",
            f"- **测试自愈重试次数**：{retry_count} 次",
            f"- **沙箱验证结果**：`{verify.get('passed_tests', 0)}/{verify.get('total_tests', 0)}` 用例通过（耗时 {verify.get('duration_ms', 0)}ms）",
        ]
    )
    return {
        "status": "completed",
        "final_report": report_md,
        "metrics": [_make_metric("reporter", started, (0, 0, 0), settings)],
        "history_logs": ["[Reporter] 交付验收完成，已生成最终 PR 摘要与完整 Git Diff。"],
    }


async def escalation_node(state: AgentState) -> dict[str, Any]:
    """节点 6B：超过最大自愈重试次数后的确定性熔断与转人工报告。"""
    settings = get_settings()
    started = time.perf_counter()
    verify = state.get("verification") or {}
    max_retries = int(state.get("max_retries", settings.max_retries))

    report_md = "\n".join(
        [
            "### 熔断告警：已达到最大自动修复重试上限（转人工介入）",
            f"- **重试上限**：已尝试 {max_retries} 轮自愈修复，仍存在未通过用例",
            f"- **最近验证结果**：{verify.get('passed_tests', 0)} 通过 / {verify.get('failed_tests', 0)} 失败",
            "- **现场保护**：当前沙箱 Diff 与失败 Traceback 均已持久化保存，可随时查看或基于该 thread_id 复盘。",
        ]
    )
    return {
        "status": "escalated",
        "final_report": report_md,
        "metrics": [_make_metric("escalation", started, (0, 0, 0), settings, status="escalated")],
        "history_logs": [f"[Escalation] 触发熔断保护（max_retries={max_retries}），保留现场并转人工排查。"],
    }
