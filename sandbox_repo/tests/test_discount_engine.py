"""订单折扣与结算规则引擎基础单元测试。"""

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
    """普通用户无优惠券订单应按原价结算。"""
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
    """VIP 会员享受 5% 基础折扣。"""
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
    """负单价商品应抛出 ValueError。"""
    order = OrderContext(
        order_id="ORD-003",
        items=[OrderItem(sku="SKU-ERR", unit_price=Decimal("-10.00"), quantity=1)],
    )
    with pytest.raises(ValueError):
        calculate_subtotal(order)


def test_unit_average_price_normal() -> None:
    """正常订单应返回正确的商品件均价。"""
    order = OrderContext(
        order_id="ORD-004",
        items=[
            OrderItem(sku="SKU-A", unit_price=Decimal("100.00"), quantity=2),
            OrderItem(sku="SKU-B", unit_price=Decimal("40.00"), quantity=1),
        ],
    )
    assert calculate_unit_average_price(order) == Decimal("80.00")

