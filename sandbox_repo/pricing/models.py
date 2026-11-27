"""订单与计费领域数据模型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal


@dataclass(frozen=True)
class OrderItem:
    """订单商品明细行。"""

    sku: str
    unit_price: Decimal
    quantity: int


@dataclass
class OrderContext:
    """订单计费上下文。"""

    order_id: str
    items: list[OrderItem]
    member_tier: Literal["normal", "vip", "svip"] = "normal"
    coupon_code: str | None = None
    coupon_discount_rate: Decimal = Decimal("0")  # 例如 0.10 表示 9 折优惠 10%


@dataclass
class PricingResult:
    """结算计费结果。"""

    order_id: str
    subtotal: Decimal
    total_discount: Decimal
    final_amount: Decimal
    applied_rules: list[str] = field(default_factory=list)

