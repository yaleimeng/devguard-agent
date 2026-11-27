"""内置业务演示场景库（适用于面试现场一键复现）。"""

from __future__ import annotations

from src.schemas import PresetScenario

PRESET_SCENARIOS: list[PresetScenario] = [
    PresetScenario(
        id="feature_tiered_discount",
        title="场景 A：新增阶梯满减与折扣封顶规则（新需求开发）",
        category="feature",
        requirement=(
            "为订单折扣引擎（pricing/discount_engine.py）新增阶梯满减规则："
            "商品原价小计满 200 元减 20 元、满 500 元减 60 元（按最高一档生效），"
            "可与会员折扣及优惠券叠加，但订单总优惠金额不得超过商品原价小计的 50%（封顶保护，"
            "并在 applied_rules 中记录 'discount_cap_applied'）。"
            "请确保保持兼容既有单元测试，并补充覆盖阶梯满减、叠加封顶的边界单元测试。"
        ),
        suggested_revise_comment=(
            "请调整架构约束：1）总优惠封顶比例收紧为 40%（而非 50%）；"
            "2）确保所有金额计算严格使用 Decimal 且保留两位小数；"
            "3）额外补充一条 SVIP 满 500 叠加 40% 优惠券触发封顶的边界单测。"
        ),
    ),
    PresetScenario(
        id="bugfix_zero_division_and_cap",
        title="场景 B：线上财务分摊除零异常与负实付金额漏洞修复（缺陷自愈）",
        category="bugfix",
        requirement=(
            "生产工单告警：1）pricing/discount_engine.py 中的 calculate_unit_average_price "
            "在订单商品列表为空或商品总数量为 0 时抛出 ZeroDivisionError，期望安全返回 Decimal('0.00')；"
            "2）calculate_order_price 未校验 coupon_discount_rate 合法区间，当折扣率大于 1 或叠加折扣"
            "超过原价小计时会导致 final_amount 为负数，要求对负数或大于 1 的 coupon_discount_rate 抛出 ValueError，"
            "且保证 final_amount 最低为 Decimal('0.00')。请修复缺陷并补充对应的回归单元测试。"
        ),
        suggested_revise_comment=(
            "同意修复方向，请补充要求：当总优惠被兜底截断使实付为 0.00 时，"
            "total_discount 也必须与 subtotal 保持严格一致（subtotal - total_discount == final_amount）。"
        ),
    ),
]

