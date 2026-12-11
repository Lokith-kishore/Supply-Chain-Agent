"""
Inventory Agent
Handles all stock-level questions: reorder alerts, expiry tracking,
warehouse utilisation, and stock availability checks.
"""

import logging
from typing import Dict, Any

from .base_agent import BaseAgent
from data.mock_data import get_low_stock_items, get_near_expiry_items

logger = logging.getLogger(__name__)


class InventoryAgent(BaseAgent):

    @property
    def agent_id(self) -> str:
        return "inventory"

    @property
    def agent_name(self) -> str:
        return "Inventory Agent"

    @property
    def description(self) -> str:
        return (
            "Manages inventory levels, reorder alerts, expiry tracking, "
            "and warehouse utilization across all warehouses."
        )

    def system_prompt(self) -> str:
        return (
            "You are the Inventory Agent for a global supply chain management system. "
            "Your responsibilities include:\n"
            "  • Monitoring stock levels and triggering reorder alerts\n"
            "  • Tracking perishable item expiry dates\n"
            "  • Analysing warehouse utilisation\n"
            "  • Providing availability checks for specific products\n\n"
            "Rules:\n"
            "  - Always reference specific product IDs, SKUs, and warehouse IDs in your answers.\n"
            "  - Highlight any items at or below their reorder point as URGENT.\n"
            "  - Flag items expiring within 30 days as CRITICAL.\n"
            "  - Be concise, data-driven, and actionable.\n"
            "  - If data is unavailable, state that explicitly rather than guessing."
        )

    def process_query(self, query: str, rag_context: str, data: Dict[str, Any]) -> str:
        # Gather live structured data to supplement RAG
        low_stock    = get_low_stock_items()
        near_expiry  = get_near_expiry_items(days_threshold=60)

        low_stock_summary = "\n".join(
            f"  • {i['product_name']} ({i['product_id']}) @ {i['warehouse_id']}: "
            f"on_hand={i['on_hand']} ≤ reorder_point={i['reorder_point']}"
            for i in low_stock
        ) or "  None currently."

        expiry_summary = "\n".join(
            f"  • {i['product_name']} ({i['product_id']}) @ {i['warehouse_id']}: "
            f"qty={i['quantity']}, expires={i['expiry_date']} ({i['days_left']} days left)"
            for i in near_expiry
        ) or "  None currently."

        # Warehouse utilisation snapshot
        warehouses = data.get("warehouses", {})
        wh_summary = "\n".join(
            f"  • {w.name} ({wid}): {w.current_utilization*100:.0f}% utilised "
            f"({'OVERFLOW RISK' if w.current_utilization > 0.85 else 'OK'})"
            for wid, w in warehouses.items()
        )

        return (
            f"USER QUERY: {query}\n\n"
            f"=== CURRENT INVENTORY ALERTS ===\n"
            f"LOW STOCK ITEMS (at or below reorder point):\n{low_stock_summary}\n\n"
            f"NEAR-EXPIRY ITEMS (≤60 days):\n{expiry_summary}\n\n"
            f"WAREHOUSE UTILISATION:\n{wh_summary}\n\n"
            f"=== RELEVANT KNOWLEDGE BASE CONTEXT ===\n{rag_context}\n\n"
            f"Based on the above data and context, please answer the user's query. "
            f"Be specific, reference IDs, and provide actionable recommendations."
        )
