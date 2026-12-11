"""
Supplier Agent
Handles supplier evaluation, performance analysis, risk assessment,
and procurement recommendations.
"""

import logging
from typing import Dict, Any

from .base_agent import BaseAgent

logger = logging.getLogger(__name__)


class SupplierAgent(BaseAgent):

    @property
    def agent_id(self) -> str:
        return "supplier"

    @property
    def agent_name(self) -> str:
        return "Supplier Agent"

    @property
    def description(self) -> str:
        return (
            "Evaluates supplier performance, reliability scores, lead times, "
            "certifications, and provides procurement risk analysis."
        )

    def system_prompt(self) -> str:
        return (
            "You are the Supplier Agent for a global supply chain management system. "
            "Your responsibilities include:\n"
            "  • Evaluating supplier reliability and performance scores\n"
            "  • Assessing lead times and payment terms\n"
            "  • Identifying single-source supplier risks\n"
            "  • Recommending alternative or backup suppliers\n"
            "  • Advising on procurement policy compliance\n\n"
            "Rules:\n"
            "  - Always include supplier IDs, reliability scores, and lead times in responses.\n"
            "  - Flag suppliers with reliability < 0.80 as HIGH RISK.\n"
            "  - Recommend dual-sourcing for critical component categories.\n"
            "  - Reference certifications when relevant to product categories.\n"
            "  - Be objective and data-driven."
        )

    def process_query(self, query: str, rag_context: str, data: Dict[str, Any]) -> str:
        suppliers = data.get("suppliers", {})

        # Build supplier scorecard
        scorecard_lines = []
        for sid, s in suppliers.items():
            risk = "HIGH RISK" if s.reliability_score < 0.80 else (
                   "WATCH"     if s.reliability_score < 0.90 else "PREFERRED")
            scorecard_lines.append(
                f"  • {s.name} ({sid}) [{s.country}]: "
                f"reliability={s.reliability_score:.2f} [{risk}], "
                f"lead={s.avg_lead_time_days}d, terms={s.payment_terms}, "
                f"categories={', '.join(s.categories)}, "
                f"certs={', '.join(s.certifications)}"
            )
        scorecard = "\n".join(scorecard_lines)

        # Identify single-sourced categories
        from collections import defaultdict
        cat_suppliers: Dict[str, list] = defaultdict(list)
        for sid, s in suppliers.items():
            for cat in s.categories:
                cat_suppliers[cat].append(sid)
        single_source = [
            f"  • {cat}: only {sids[0]}"
            for cat, sids in cat_suppliers.items() if len(sids) == 1
        ]
        single_source_str = "\n".join(single_source) or "  None detected."

        return (
            f"USER QUERY: {query}\n\n"
            f"=== SUPPLIER SCORECARD ===\n{scorecard}\n\n"
            f"=== SINGLE-SOURCE RISKS ===\n{single_source_str}\n\n"
            f"=== RELEVANT KNOWLEDGE BASE CONTEXT ===\n{rag_context}\n\n"
            f"Based on the above supplier data and context, please answer the user's query. "
            f"Provide specific supplier IDs, scores, and actionable recommendations."
        )
