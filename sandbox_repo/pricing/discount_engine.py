"""企业订单折扣与结算规则引擎。

说明：本模块作为 DevGuard-Agent 的业务靶场，包含基础订单计费逻辑，
并故意保留了清晰的新需求扩展点与若干典型边界缺陷，用于演示：
1. 新需求开发（如阶梯满减 + VIP 折扣叠加且总优惠封顶）
2. 线上缺陷自动定位、人工审批确认、修复与回归测试自愈
"""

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
            raise ValueError(f"商品 {item.sku} 的单价与数量不能为负数")
        total += item.unit_price * Decimal(item.quantity)
    return _quantize(total)


def calculate_unit_average_price(order: OrderContext) -> Decimal:
    """计算订单商品件均价（用于财务分摊报表）。

    已知待修复缺陷（用于 Bugfix 演示场景）：
    当订单商品列表为空或所有商品数量总和为 0 时，直接相除会抛出 ZeroDivisionError。
    """
    subtotal = calculate_subtotal(order)
    total_qty = sum(item.quantity for item in order.items)
    # BUG: 未处理 total_qty == 0 的边界情况
    return _quantize(subtotal / Decimal(total_qty))


def calculate_order_price(order: OrderContext) -> PricingResult:
    """执行订单结算并应用折扣规则。

    当前基线规则：
    1. VIP 会员享受 5% 折扣，SVIP 会员享受 10% 折扣；
    2. 若传入 coupon_discount_rate，则按小计比例叠加立减。
    """
    subtotal = calculate_subtotal(order)
    applied_rules: list[str] = []
    total_discount = Decimal("0")

    # 会员折扣
    if order.member_tier == "vip":
        vip_discount = _quantize(subtotal * Decimal("0.05"))
        total_discount += vip_discount
        applied_rules.append("member_vip_5pct")
    elif order.member_tier == "svip":
        svip_discount = _quantize(subtotal * Decimal("0.10"))
        total_discount += svip_discount
        applied_rules.append("member_svip_10pct")

    # 优惠券比例折扣（注意：未校验 coupon_discount_rate > 1 或总优惠超过小计的边界）
    if order.coupon_discount_rate > 0:
        coupon_discount = _quantize(subtotal * order.coupon_discount_rate)
        total_discount += coupon_discount
        applied_rules.append(f"coupon_{order.coupon_code or 'rate'}")

    final_amount = _quantize(subtotal - total_discount)
    return PricingResult(
        order_id=order.order_id,
        subtotal=subtotal,
        total_discount=_quantize(total_discount),
        final_amount=final_amount,
        applied_rules=applied_rules,
    )

