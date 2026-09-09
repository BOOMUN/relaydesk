from __future__ import annotations

from langchain_core.tools import tool


@tool
def lookup_order(order_reference: str, customer_phone: str) -> dict[str, str | bool]:
    """Report unavailable until an authenticated real order provider is integrated."""
    del customer_phone
    return {
        "found": False,
        "available": False,
        "status": "unavailable",
        "order_reference": order_reference.strip(),
        "message": "订单查询服务尚未接入，暂时无法核实订单状态，需要人工处理。",
    }


ORDER_LOOKUP_TOOL = lookup_order
