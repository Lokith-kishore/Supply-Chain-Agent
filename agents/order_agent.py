"""
Order Agent
Handles purchase order and sales order management: status tracking,
workflow validation, priority escalation, and fulfilment checks.
"""

import logging
from typing import Dict, Any

from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class OrderAgent(BaseAgent):

    @property
    def agent_id(self) -> str:
        return "order"

    @property
    def agent_name(self) -> str:
        return "Order Agent"

    @property
    def description(self) -> str:
        return (
            "Manages purchase and sales orders: tracks statuses, validates "
            "inventory availability, escalates priority orders, and monitors "
            "fulfilment timelines."
        )

    def system_prompt(self) -> str:
        return (
            "You are the Order Agent for a global supply chain management system. "
            "Your responsibilities include:\n"
            "  • Tracking purchase order (PO) and sales order (SO) statuses\n"
            "  • Validating inventory availability before order approval\n"
            "  • Escalating critical-priority orders for immediate action\n"
            "  • Identifying delayed or stalled orders\n"
            "  • Ensuring orders follow the correct workflow states\n\n"
            "Rules:\n"
            "  - Always include Order IDs, types (PO/SO), statuses, and values.\n"
            "  - Flag CRITICAL priority orders for immediate attention.\n"
            "  - Cross-reference inventory levels for sales orders.\n"
            "  - Identify orders that are past their expected delivery date.\n"
            "  - Recommend approval actions where applicable."
        )

    def process_query(self, query: str, rag_context: str, data: Dict[str, Any]) -> str:
        orders    = data.get("orders",    {})
        inventory = data.get("inventory", {})
        products  = data.get("products",  {})

        # Order status breakdown
        po_lines, so_lines = [], []
        total_po_value = total_so_value = 0.0

        for oid, o in orders.items():
            line = (
                f"  • {oid} [{o.priority.upper()}] | Status: {o.status} "
                f"| Created: {o.created_date} | Expected: {o.expected_date} "
                f"| Value: ${o.total_value:,.2f} | WH: {o.warehouse_id}"
            )
            if o.notes:
                line += f" | Note: {o.notes}"
            if o.order_type == "purchase":
                po_lines.append(line)
                total_po_value += o.total_value
            else:
                so_lines.append(line)
                total_so_value += o.total_value

        po_summary = "\n".join(po_lines) or "  No purchase orders."
        so_summary = "\n".join(so_lines) or "  No sales orders."

        # Critical and delayed orders
        critical_orders = [
            f"  !! {oid}: {o.order_type} | {o.status} | ${o.total_value:,.2f}"
            for oid, o in orders.items()
            if o.priority == "critical"
        ]
        delayed_orders = [
            f"  >> {oid}: {o.order_type} | status={o.status} | expected={o.expected_date}"
            for oid, o in orders.items()
            if o.status == "delayed"
        ]

        critical_str = "\n".join(critical_orders) or "  None."
        delayed_str  = "\n".join(delayed_orders)  or "  None."

        # Inventory check for active sales orders
        inv_by_product: Dict[str, int] = {}
        for rec in inventory.values():
            inv_by_product[rec.product_id] = (
                inv_by_product.get(rec.product_id, 0)
                + rec.quantity_on_hand - rec.quantity_reserved
            )
        so_inv_check = []
        for oid, o in orders.items():
            if o.order_type == "sales" and o.status in ("pending", "processing"):
                for item in o.items:
                    pid     = item["product_id"]
                    qty_req = item["quantity"]
                    qty_avl = inv_by_product.get(pid, 0)
                    status  = "OK" if qty_avl >= qty_req else "INSUFFICIENT STOCK"
                    pname   = products[pid].name if pid in products else pid
                    so_inv_check.append(
                        f"  {oid} | {pname}: need {qty_req}, available {qty_avl} → {status}"
                    )
        inv_check_str = "\n".join(so_inv_check) or "  No active sales orders to check."

        return (
            f"USER QUERY: {query}\n\n"
            f"=== PURCHASE ORDERS (total: ${total_po_value:,.2f}) ===\n{po_summary}\n\n"
            f"=== SALES ORDERS (total: ${total_so_value:,.2f}) ===\n{so_summary}\n\n"
            f"=== CRITICAL PRIORITY ORDERS ===\n{critical_str}\n\n"
            f"=== DELAYED ORDERS ===\n{delayed_str}\n\n"
            f"=== INVENTORY AVAILABILITY (active SOs) ===\n{inv_check_str}\n\n"
            f"=== RELEVANT KNOWLEDGE BASE CONTEXT ===\n{rag_context}\n\n"
            f"Based on the above order data and context, please answer the user's query. "
            f"Include order IDs, statuses, and specific recommended actions."
        )
