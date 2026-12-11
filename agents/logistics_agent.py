"""
Logistics Agent
Handles shipment tracking, delay analysis, carrier selection,
freight cost optimisation, and route planning.
"""

import logging
from typing import Dict, Any

from .base_agent import BaseAgent
from data.mock_data import get_delayed_shipments

logger = logging.getLogger(__name__)


class LogisticsAgent(BaseAgent):

    @property
    def agent_id(self) -> str:
        return "logistics"

    @property
    def agent_name(self) -> str:
        return "Logistics Agent"

    @property
    def description(self) -> str:
        return (
            "Tracks shipments, analyses delays, recommends freight modes, "
            "and optimises carrier selection and routing."
        )

    def system_prompt(self) -> str:
        return (
            "You are the Logistics Agent for a global supply chain management system. "
            "Your responsibilities include:\n"
            "  • Tracking shipment statuses and ETAs\n"
            "  • Investigating and resolving shipment delays\n"
            "  • Recommending optimal freight modes (air/sea/road/rail)\n"
            "  • Analysing freight costs and identifying savings\n"
            "  • Ensuring hazmat and cold-chain compliance\n\n"
            "Rules:\n"
            "  - Always include shipment IDs, tracking numbers, and carrier names.\n"
            "  - Escalate any shipment delayed >2 days past ETA as CRITICAL.\n"
            "  - Recommend air freight for urgent/high-value shipments, sea for bulk.\n"
            "  - Always flag hazmat shipments requiring special handling.\n"
            "  - Provide ETA impact analysis when a delay is reported."
        )

    def process_query(self, query: str, rag_context: str, data: Dict[str, Any]) -> str:
        logistics  = data.get("logistics", {})
        orders     = data.get("orders",    {})
        delayed    = get_delayed_shipments()

        # Active shipments summary
        active_lines = []
        for shid, l in logistics.items():
            order_priority = ""
            if l.order_id in orders:
                order_priority = f" [Order priority: {orders[l.order_id].priority}]"
            active_lines.append(
                f"  • {shid} | {l.order_id}{order_priority} | {l.origin} → {l.destination} "
                f"| {l.carrier} ({l.mode}) | Status: {l.status} "
                f"| ETA: {l.estimated_arrival} | Cost: ${l.freight_cost:.2f}"
            )
        active_summary = "\n".join(active_lines) or "  No active shipments."

        # Delayed shipments detail
        if delayed:
            delay_lines = [
                f"  DELAYED {d.shipment_id} ({d.order_id}): {d.origin} -> {d.destination} "
                f"| Reason: {d.delay_reason or 'Unknown'}"
                for d in delayed
            ]
            delay_summary = "\n".join(delay_lines)
        else:
            delay_summary = "  No delayed shipments currently."

        # Freight cost analysis by mode
        mode_costs: Dict[str, list] = {}
        for l in logistics.values():
            mode_costs.setdefault(l.mode, []).append(l.freight_cost)
        cost_analysis = "\n".join(
            f"  • {mode.upper()}: avg=${sum(costs)/len(costs):.2f}, "
            f"total=${sum(costs):.2f} across {len(costs)} shipment(s)"
            for mode, costs in mode_costs.items()
        )

        return (
            f"USER QUERY: {query}\n\n"
            f"=== ALL ACTIVE SHIPMENTS ===\n{active_summary}\n\n"
            f"=== DELAYED SHIPMENTS ===\n{delay_summary}\n\n"
            f"=== FREIGHT COST BY MODE ===\n{cost_analysis}\n\n"
            f"=== RELEVANT KNOWLEDGE BASE CONTEXT ===\n{rag_context}\n\n"
            f"Based on the above logistics data and context, please answer the user's query. "
            f"Include shipment IDs, tracking numbers, and specific recommendations."
        )
