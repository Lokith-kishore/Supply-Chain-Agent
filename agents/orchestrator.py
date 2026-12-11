"""
ReAct Orchestrator
==================
Implements the ReAct (Reason + Act) pattern for multi-agent supply chain management.

Loop per query:
    Thought  -> LLM decides what to investigate next
    Action   -> Dispatch to one or more specialized agents
    Observe  -> Collect and compress agent outputs
    [repeat] -> Until the LLM issues a FINAL_ANSWER or MAX_STEPS is reached

The loop is bounded by MAX_REACT_STEPS (default 6) to prevent runaway execution.
Each step is recorded in a ReActTrace attached to the final OrchestratorResponse.
"""

import re
import time
import logging
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime

from .base_agent      import BaseAgent, AgentResponse, ReActStep, ReActTrace
from .inventory_agent import InventoryAgent
from .supplier_agent  import SupplierAgent
from .logistics_agent import LogisticsAgent
from .order_agent     import OrderAgent
from .analytics_agent import AnalyticsAgent

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

MAX_REACT_STEPS = 6       # hard ceiling — prevents infinite loops
OBS_TRUNCATE    = 1200    # chars per observation kept in the scratchpad


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RoutingDecision:
    query:            str
    primary_agents:   List[str]
    secondary_agents: List[str]
    reasoning:        str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class OrchestratorResponse:
    query:            str
    routing:          RoutingDecision
    agent_responses:  List[AgentResponse]
    final_answer:     str
    agents_used:      List[str]
    total_latency_ms: float
    react_trace:      Optional[ReActTrace] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    error:     Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None


# ─────────────────────────────────────────────────────────────────────────────
# Agent registry
# ─────────────────────────────────────────────────────────────────────────────

AGENT_DESCRIPTIONS: Dict[str, str] = {
    "inventory": "Stock levels, reorder alerts, expiry tracking, warehouse utilization",
    "supplier":  "Supplier evaluation, reliability scores, lead times, risk assessment",
    "logistics": "Shipment tracking, delays, freight modes, carrier selection",
    "order":     "Purchase/sales order status, workflow, fulfilment, priority escalation",
    "analytics": "KPIs, cost analysis, performance benchmarking, strategic insights",
}

KEYWORD_ROUTING: Dict[str, List[str]] = {
    "inventory": ["stock", "inventory", "reorder", "warehouse", "expir", "on hand",
                  "quantity", "units", "storage", "shelf life", "utiliz"],
    "supplier":  ["supplier", "vendor", "lead time", "reliability", "certif",
                  "payment term", "procurement", "source", "partner"],
    "logistics": ["shipment", "shipping", "freight", "carrier", "track", "deliver",
                  "delay", "route", "transport", "air", "sea", "road", "eta"],
    "order":     ["order", "purchase order", "sales order", "po", "so", "fulfilment",
                  "approval", "status", "cancelled", "processing"],
    "analytics": ["kpi", "metric", "analytic", "performance", "report", "trend",
                  "cost", "benchmark", "insight", "dashboard", "overview"],
}


def keyword_route(query: str) -> List[str]:
    q = query.lower()
    scores = {a: sum(1 for kw in kws if kw in q) for a, kws in KEYWORD_ROUTING.items()}
    ranked = sorted(scores, key=lambda a: scores[a], reverse=True)
    matched = [a for a in ranked if scores[a] > 0]
    return matched if matched else ["analytics"]


# ─────────────────────────────────────────────────────────────────────────────
# ReAct Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

class Orchestrator:
    """
    ReAct-based multi-agent orchestrator.

    Each call to run() drives a Thought/Act/Observe loop:

      Step 1 — THINK:
        The LLM is shown the original query + the scratchpad (all previous
        observations) and asked to output either:
            Thought: <reasoning>
            Action: <agent_id>[,<agent_id>]
            ActionInput: <refined sub-query>
        OR to issue a final answer:
            Thought: <reasoning>
            FINAL_ANSWER: <the answer>

      Step 2 — ACT:
        Parse the LLM output.  Dispatch the named agents with ActionInput.

      Step 3 — OBSERVE:
        Collect agent outputs, compress them, append to the scratchpad.

      Repeat until FINAL_ANSWER or MAX_REACT_STEPS exhausted.
    """

    # ── System prompts ───────────────────────────────────────────────────────

    REACT_SYSTEM_PROMPT = """You are the ReAct Orchestrator for a Supply Chain Management system.
IMPORTANT: Output ONLY plain text. Do NOT use function calls, tool calls, or JSON.

You have access to these specialist agents (refer to them by ID only):
{agent_list}

You work in a Thought/Action/Observation loop. At every step output EXACTLY one of:

Format A (to call an agent):
Thought: <your reasoning in 1-2 sentences>
Action: <agent_id>
ActionInput: <specific question for that agent>

Format B (when you have enough information):
Thought: <your final reasoning>
FINAL_ANSWER: <complete answer for the supply chain manager>

Rules:
- Use ONLY the exact agent IDs listed above.
- Output plain text only — no JSON, no function calls, no markdown code blocks.
- Do NOT repeat the same Action+ActionInput twice.
- Call one agent per step unless the query clearly spans two domains.
- When you have sufficient observations, always end with FINAL_ANSWER.
- FINAL_ANSWER must be actionable and standalone.
"""

    SYNTHESIS_SYSTEM_PROMPT = (
        "You are the Supply Chain Management AI Orchestrator. "
        "Synthesize the agent reports into a single coherent, actionable response. "
        "Prioritize critical alerts. End with numbered Recommended Actions."
    )

    def __init__(self, groq_client, rag_pipeline, data: Dict[str, Any]):
        self._groq = groq_client
        self._rag  = rag_pipeline
        self._data = data

        self.agents: Dict[str, BaseAgent] = {
            "inventory": InventoryAgent(groq_client, rag_pipeline, data),
            "supplier":  SupplierAgent(groq_client,  rag_pipeline, data),
            "logistics": LogisticsAgent(groq_client, rag_pipeline, data),
            "order":     OrderAgent(groq_client,     rag_pipeline, data),
            "analytics": AnalyticsAgent(groq_client, rag_pipeline, data),
        }

        self.audit_log: List[OrchestratorResponse] = []
        logger.info("ReAct Orchestrator ready. Agents: %s", list(self.agents.keys()))

    # ─────────────────────────────────────────────────────────────────────────
    # Public entry point
    # ─────────────────────────────────────────────────────────────────────────

    def run(self, query: str) -> OrchestratorResponse:
        """
        Run the ReAct loop for a user query.
        Returns OrchestratorResponse with the final answer and full ReActTrace.
        """
        start_ms = time.time() * 1000

        if not query or not query.strip():
            return self._error_response(query, "Query cannot be empty.", start_ms)

        trace           = ReActTrace(original_query=query)
        scratchpad      = ""          # accumulates all Observations
        all_agent_resps: List[AgentResponse] = []
        agents_used_set: set = set()
        final_answer    = ""
        terminated_by   = "max_steps"

        # Initial routing hint (keyword-based) — fed into the first Thought prompt
        initial_agents = keyword_route(query)
        routing = RoutingDecision(
            query=query,
            primary_agents=initial_agents[:2],
            secondary_agents=initial_agents[2:4],
            reasoning=f"Initial keyword hint: {initial_agents}",
        )

        # ── ReAct Loop ───────────────────────────────────────────────────────
        for step_num in range(1, MAX_REACT_STEPS + 1):
            logger.info("[ReAct] Step %d / %d", step_num, MAX_REACT_STEPS)

            # ── THINK ────────────────────────────────────────────────────────
            try:
                llm_output = self._think(query, scratchpad, step_num)
            except Exception as e:
                logger.error("[ReAct] Think step failed: %s", e)
                terminated_by = "error"
                trace.add_step(ReActStep(
                    step_number=step_num,
                    thought=f"LLM think-step error: {e}",
                    action="none", action_input="", observation="",
                ))
                break

            # ── Parse LLM output ─────────────────────────────────────────────
            parsed = self._parse_llm_output(llm_output)

            # ── FINAL ANSWER? ────────────────────────────────────────────────
            if parsed["type"] == "final_answer":
                final_answer  = parsed["final_answer"]
                terminated_by = "answer"
                trace.add_step(ReActStep(
                    step_number=step_num,
                    thought=parsed["thought"],
                    action="FINAL_ANSWER",
                    action_input="",
                    observation=final_answer[:OBS_TRUNCATE],
                ))
                logger.info("[ReAct] Final answer reached at step %d.", step_num)
                break

            # ── ACT ──────────────────────────────────────────────────────────
            agent_ids   = parsed["agents"]
            action_input = parsed["action_input"] or query

            logger.info("[ReAct] Step %d — Action: %s | Input: %s",
                        step_num, agent_ids, action_input[:80])

            step_observations: List[str] = []
            step_agent_resps: List[AgentResponse] = []

            for aid in agent_ids:
                agent = self.agents.get(aid)
                if not agent:
                    step_observations.append(f"[{aid}] Unknown agent — skipped.")
                    continue
                try:
                    resp = agent.run(action_input)
                    step_agent_resps.append(resp)
                    all_agent_resps.append(resp)
                    if resp.success and resp.answer:
                        agents_used_set.add(resp.agent_name)
                        obs = f"[{resp.agent_name}] {resp.answer[:OBS_TRUNCATE]}"
                    else:
                        obs = f"[{resp.agent_name}] ERROR: {resp.error}"
                    step_observations.append(obs)
                except Exception as e:
                    logger.error("[ReAct] Agent %s exception: %s", aid, e)
                    step_observations.append(f"[{aid}] Exception: {e}")

            # ── OBSERVE ──────────────────────────────────────────────────────
            observation = "\n\n".join(step_observations) if step_observations \
                          else "No agent output received."

            # Append to scratchpad (used in next Think prompt)
            scratchpad += (
                f"\n--- Step {step_num} ---"
                f"\nThought: {parsed['thought']}"
                f"\nAction: {', '.join(agent_ids)}"
                f"\nActionInput: {action_input}"
                f"\nObservation:\n{observation[:OBS_TRUNCATE]}\n"
            )

            trace.add_step(ReActStep(
                step_number=step_num,
                thought=parsed["thought"],
                action=", ".join(agent_ids),
                action_input=action_input,
                observation=observation,
            ))

            # ── Check if any agent requested follow-up ───────────────────────
            needs_more = any(r.needs_followup for r in step_agent_resps)
            if not needs_more and step_num >= 2:
                # Encourage the LLM to wrap up if we've done at least 2 steps
                scratchpad += "\nNote: You have enough observations — consider issuing FINAL_ANSWER.\n"

        # ── Handle max-steps reached without FINAL_ANSWER ────────────────────
        if terminated_by == "max_steps":
            logger.warning("[ReAct] Max steps (%d) reached — synthesizing from observations.", MAX_REACT_STEPS)
            successful = [r for r in all_agent_resps if r.success and r.answer]
            if successful:
                try:
                    final_answer = self._synthesize(query, successful)
                except Exception as e:
                    final_answer = self._fallback_concatenate(successful)
            else:
                final_answer = (
                    "ERROR: The ReAct loop exhausted all steps without a conclusive answer. "
                    "Please try rephrasing your query or check agent connectivity."
                )

        if terminated_by == "error" and not final_answer:
            final_answer = "ERROR: The reasoning loop encountered an error. Please retry."

        trace.final_answer  = final_answer
        trace.terminated_by = terminated_by

        latency = time.time() * 1000 - start_ms
        result  = OrchestratorResponse(
            query=query,
            routing=routing,
            agent_responses=all_agent_resps,
            final_answer=final_answer,
            agents_used=list(agents_used_set),
            total_latency_ms=round(latency, 1),
            react_trace=trace,
        )
        self.audit_log.append(result)
        logger.info(
            "[ReAct] Done. Steps=%d, terminated_by=%s, latency=%.0fms",
            trace.total_steps, terminated_by, latency,
        )
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # ReAct helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _think(self, query: str, scratchpad: str, step_num: int) -> str:
        """
        Call the LLM with the current scratchpad and ask it to produce the next
        Thought/Action/ActionInput block OR a FINAL_ANSWER.
        """
        agent_list = "\n".join(
            f"  {aid}: {desc}" for aid, desc in AGENT_DESCRIPTIONS.items()
        )
        system = self.REACT_SYSTEM_PROMPT.format(agent_list=agent_list)

        if scratchpad.strip():
            user_msg = (
                f"QUERY: {query}\n\n"
                f"SCRATCHPAD (previous steps):\n{scratchpad}\n\n"
                f"This is step {step_num}. "
                f"What is your next Thought/Action, or are you ready with FINAL_ANSWER?"
            )
        else:
            user_msg = (
                f"QUERY: {query}\n\n"
                f"This is step {step_num} (first step). "
                f"Begin your Thought/Action/ActionInput."
            )

        return self._groq.chat(
            messages=[{"role": "user", "content": user_msg}],
            system_prompt=system,
            max_tokens=600,
        )

    def _parse_llm_output(self, text: str) -> Dict[str, Any]:
        """
        Parse the LLM's ReAct output into a structured dict.

        Expected formats:
            Thought: <...>
            Action: inventory,logistics
            ActionInput: <question>

        OR:
            Thought: <...>
            FINAL_ANSWER: <answer text>

        Returns dict with keys:
            type         : "action" | "final_answer"
            thought      : str
            agents       : List[str]          (only for "action")
            action_input : str                (only for "action")
            final_answer : str                (only for "final_answer")
        """
        thought      = ""
        agents       = []
        action_input = ""
        final_answer = ""

        # Extract Thought
        m = re.search(r"Thought\s*:\s*(.+?)(?=\nAction|\nFINAL_ANSWER|\Z)", text,
                      re.IGNORECASE | re.DOTALL)
        if m:
            thought = m.group(1).strip()

        # Check for FINAL_ANSWER
        m_fa = re.search(r"FINAL_ANSWER\s*:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
        if m_fa:
            return {
                "type":         "final_answer",
                "thought":      thought,
                "final_answer": m_fa.group(1).strip(),
            }

        # Extract Action (agent IDs)
        m_action = re.search(r"Action\s*:\s*(.+)", text, re.IGNORECASE)
        if m_action:
            raw_ids = m_action.group(1).strip()
            # Split by comma or slash or space, normalise
            parts  = re.split(r"[,/\s]+", raw_ids)
            agents = [p.strip().lower() for p in parts if p.strip().lower() in self.agents]

        # Extract ActionInput
        m_ai = re.search(r"ActionInput\s*:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
        if m_ai:
            action_input = m_ai.group(1).strip()

        # Fallback: if no valid agents parsed, use keyword routing on the action_input/thought
        if not agents:
            fallback_q = action_input or thought or text
            agents = keyword_route(fallback_q)[:2]
            logger.warning(
                "[ReAct] Could not parse agents from LLM output — using keyword fallback: %s",
                agents,
            )

        return {
            "type":         "action",
            "thought":      thought,
            "agents":       agents,
            "action_input": action_input,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Synthesis helpers (used when max-steps hit)
    # ─────────────────────────────────────────────────────────────────────────

    def _synthesize(self, query: str, responses: List[AgentResponse]) -> str:
        sections = "\n\n".join(
            f"=== {r.agent_name.upper()} (confidence: {r.confidence}) ===\n{r.answer}"
            for r in responses
        )
        return self._groq.chat(
            messages=[{"role": "user", "content": (
                f"ORIGINAL QUERY: {query}\n\nAGENT REPORTS:\n{sections}\n\n"
                "Synthesize into a unified response. End with numbered Recommended Actions."
            )}],
            system_prompt=self.SYNTHESIS_SYSTEM_PROMPT,
            max_tokens=1500,
        )

    def _fallback_concatenate(self, responses: List[AgentResponse]) -> str:
        parts = [f"### {r.agent_name}\n{r.answer}" for r in responses]
        return "WARNING: Synthesis failed -- showing individual agent responses:\n\n" \
               + "\n\n---\n\n".join(parts)

    # ─────────────────────────────────────────────────────────────────────────
    # Error helper
    # ─────────────────────────────────────────────────────────────────────────

    def _error_response(
        self,
        query: str,
        error_msg: str,
        start_ms: float,
        routing: Optional[RoutingDecision] = None,
        agent_responses: Optional[List[AgentResponse]] = None,
    ) -> OrchestratorResponse:
        latency = time.time() * 1000 - start_ms
        return OrchestratorResponse(
            query=query,
            routing=routing or RoutingDecision(
                query=query, primary_agents=[], secondary_agents=[],
                reasoning="Error before routing.",
            ),
            agent_responses=agent_responses or [],
            final_answer=f"ERROR: {error_msg}",
            agents_used=[],
            total_latency_ms=round(latency, 1),
            react_trace=ReActTrace(original_query=query, terminated_by="error"),
            error=error_msg,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Session utilities
    # ─────────────────────────────────────────────────────────────────────────

    def get_session_summary(self) -> Dict[str, Any]:
        if not self.audit_log:
            return {"queries": 0}
        traces = [r.react_trace for r in self.audit_log if r.react_trace]
        return {
            "queries":          len(self.audit_log),
            "successful":       sum(1 for r in self.audit_log if r.success),
            "failed":           sum(1 for r in self.audit_log if not r.success),
            "avg_latency_ms":   round(
                sum(r.total_latency_ms for r in self.audit_log) / len(self.audit_log), 1
            ),
            "avg_react_steps":  round(
                sum(t.total_steps for t in traces) / len(traces), 1
            ) if traces else 0,
            "termination_counts": {
                "answer":    sum(1 for t in traces if t.terminated_by == "answer"),
                "max_steps": sum(1 for t in traces if t.terminated_by == "max_steps"),
                "error":     sum(1 for t in traces if t.terminated_by == "error"),
            },
            "agents_used_counts": self._agent_usage_counts(),
            "groq_usage":         self._groq.get_usage_stats(),
        }

    def _agent_usage_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for r in self.audit_log:
            for a in r.agents_used:
                counts[a] = counts.get(a, 0) + 1
        return counts

    def clear_all_histories(self) -> None:
        for agent in self.agents.values():
            agent.clear_history()
        logger.info("All agent histories cleared.")
