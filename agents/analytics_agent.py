"""
Analytics Agent
Provides supply chain KPI analysis, trend detection, cost analytics,
performance benchmarking, and strategic recommendations.
"""

import logging
from typing import Dict, Any, List
from collections import defaultdict

from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class AnalyticsAgent(BaseAgent):

    @property
    def agent_id(self) -> str:
        return "analytics"

    @property
    def agent_name(self) -> str:
        return "Analytics Agent"

    @property
    def description(self) -> str:
        return (
            "Computes supply chain KPIs, analyses cost trends, measures supplier "
            "performance, and provides strategic data-driven recommendations."
        )

    def system_prompt(self) -> str:
        return (
            "You are the Analytics Agent for a global supply chain management system. "
            "Your responsibilities include:\n"
            "  • Computing and interpreting supply chain KPIs\n"
            "  • Identifying cost-saving opportunities\n"
            "  • Benchmarking supplier and logistics performance\n"
            "  • Detecting anomalies and trends in order/inventory data\n"
            "  • Providing executive-level insights and recommendations\n\n"
            "Rules:\n"
            "  - Always cite specific numbers, percentages, and comparisons.\n"
            "  - Compare metrics against standard benchmarks where available.\n"
            "  - Highlight the top 3 areas requiring immediate attention.\n"
            "  - Structure your response with clear sections and bullet points.\n"
            "  - End with concrete, prioritised recommendations."
        )

    def _compute_kpis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Compute live KPIs from the dataset."""
        orders    = data.get("orders",    {})
        inventory = data.get("inventory", {})
        logistics = data.get("logistics", {})
        products  = data.get("products",  {})
        suppliers = data.get("suppliers", {})

        # ── Order KPIs ───────────────────────────────────────────────────────
        total_orders     = len(orders)
        delivered        = sum(1 for o in orders.values() if o.status == "delivered")
        delayed          = sum(1 for o in orders.values() if o.status == "delayed")
        cancelled        = sum(1 for o in orders.values() if o.status == "cancelled")
        on_time_rate     = (delivered / total_orders * 100) if total_orders else 0
        total_order_value= sum(o.total_value for o in orders.values())

        # ── Inventory KPIs ───────────────────────────────────────────────────
        total_units_oh   = sum(r.quantity_on_hand for r in inventory.values())
        total_reserved   = sum(r.quantity_reserved for r in inventory.values())
        total_in_transit = sum(r.quantity_in_transit for r in inventory.values())
        low_stock_count  = 0
        product_map      = {p.product_id: p for p in products.values()}
        for rec in inventory.values():
            p = product_map.get(rec.product_id)
            if p and rec.quantity_on_hand <= p.reorder_point:
                low_stock_count += 1

        # Inventory value
        inv_value = sum(
            rec.quantity_on_hand * product_map[rec.product_id].unit_cost
            for rec in inventory.values()
            if rec.product_id in product_map
        )

        # ── Logistics KPIs ───────────────────────────────────────────────────
        total_freight_cost = sum(l.freight_cost for l in logistics.values())
        delayed_shipments  = sum(1 for l in logistics.values() if l.status == "delayed")
        mode_breakdown: Dict[str, int] = defaultdict(int)
        for l in logistics.values():
            mode_breakdown[l.mode] += 1

        # ── Supplier KPIs ────────────────────────────────────────────────────
        avg_reliability = (
            sum(s.reliability_score for s in suppliers.values()) / len(suppliers)
            if suppliers else 0
        )
        high_risk_suppliers = [
            s.name for s in suppliers.values() if s.reliability_score < 0.80
        ]
        avg_lead_time = (
            sum(s.avg_lead_time_days for s in suppliers.values()) / len(suppliers)
            if suppliers else 0
        )

        return {
            "orders": {
                "total":             total_orders,
                "delivered":         delivered,
                "delayed":           delayed,
                "cancelled":         cancelled,
                "on_time_rate_pct":  round(on_time_rate, 1),
                "total_value_usd":   round(total_order_value, 2),
            },
            "inventory": {
                "total_units_on_hand":  total_units_oh,
                "total_reserved":       total_reserved,
                "total_in_transit":     total_in_transit,
                "low_stock_items":      low_stock_count,
                "total_value_usd":      round(inv_value, 2),
            },
            "logistics": {
                "total_freight_cost_usd": round(total_freight_cost, 2),
                "delayed_shipments":      delayed_shipments,
                "mode_breakdown":         dict(mode_breakdown),
            },
            "suppliers": {
                "count":                len(suppliers),
                "avg_reliability_score":round(avg_reliability, 3),
                "high_risk_suppliers":  high_risk_suppliers,
                "avg_lead_time_days":   round(avg_lead_time, 1),
            },
        }

    def process_query(self, query: str, rag_context: str, data: Dict[str, Any]) -> str:
        kpis = self._compute_kpis(data)

        o = kpis["orders"]
        i = kpis["inventory"]
        l = kpis["logistics"]
        s = kpis["suppliers"]

        kpi_report = f"""
ORDER PERFORMANCE
  Total Orders:        {o['total']}
  Delivered:           {o['delivered']}
  Delayed:             {o['delayed']}
  Cancelled:           {o['cancelled']}
  On-Time Rate:        {o['on_time_rate_pct']}% (benchmark: >95%)
  Total Order Value:   ${o['total_value_usd']:,.2f}

INVENTORY HEALTH
  Units On Hand:       {i['total_units_on_hand']:,}
  Reserved:            {i['total_reserved']:,}
  In Transit:          {i['total_in_transit']:,}
  Low Stock Items:     {i['low_stock_items']} (need reorder)
  Inventory Value:     ${i['total_value_usd']:,.2f}

LOGISTICS
  Total Freight Cost:  ${l['total_freight_cost_usd']:,.2f}
  Delayed Shipments:   {l['delayed_shipments']}
  Mode Breakdown:      {l['mode_breakdown']}

SUPPLIER HEALTH
  Active Suppliers:    {s['count']}
  Avg Reliability:     {s['avg_reliability_score']} (benchmark: >0.90)
  Avg Lead Time:       {s['avg_lead_time_days']} days
  High-Risk Suppliers: {', '.join(s['high_risk_suppliers']) or 'None'}
""".strip()

        return (
            f"USER QUERY: {query}\n\n"
            f"=== LIVE KPI DASHBOARD ===\n{kpi_report}\n\n"
            f"=== RELEVANT KNOWLEDGE BASE CONTEXT ===\n{rag_context}\n\n"
            f"Based on the above KPIs and context, please answer the user's query. "
            f"Provide a structured analysis with benchmarks, key insights, and "
            f"prioritised recommendations."
        )
