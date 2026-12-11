"""
Base Agent
Abstract base class all specialized agents inherit from.
Provides: RAG context injection, Groq LLM call, conversation memory,
structured response formatting, and error handling.
"""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class AgentMessage:
    role:      str       # "user" | "assistant" | "system"
    content:   str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    agent_id:  str = ""


@dataclass
class AgentResponse:
    agent_id:   str
    agent_name: str
    query:      str
    answer:     str
    context_used: List[Dict[str, Any]]
    confidence: str      # "high" | "medium" | "low"
    timestamp:  str = field(default_factory=lambda: datetime.now().isoformat())
    error:      Optional[str] = None
    metadata:   Dict[str, Any] = field(default_factory=dict)
    # ReAct support: agent can signal it needs another iteration
    needs_followup:  bool = False
    followup_reason: str  = ""

    @property
    def success(self) -> bool:
        return self.error is None


# ─────────────────────────────────────────────────────────────────────────────
# ReAct Trace Structures
# Used by the Orchestrator to record every Thought/Act/Observe cycle.
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ReActStep:
    """
    One iteration of the ReAct loop.

    thought     : The orchestrator's reasoning about what to do next.
    action      : Which agent(s) were invoked (e.g. "inventory, logistics").
    action_input: The exact query sent to those agents.
    observation : The agents' combined output for this step.
    step_number : 1-based index within the loop.
    """
    step_number:  int
    thought:      str
    action:       str
    action_input: str
    observation:  str
    timestamp:    str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ReActTrace:
    """
    Complete trace of a ReAct run: the sequence of steps plus the final answer.
    Attached to every OrchestratorResponse so callers can inspect the reasoning.
    """
    original_query: str
    steps:          List[ReActStep] = field(default_factory=list)
    final_answer:   str = ""
    total_steps:    int = 0
    terminated_by:  str = ""   # "answer" | "max_steps" | "error"

    def add_step(self, step: ReActStep) -> None:
        self.steps.append(step)
        self.total_steps = len(self.steps)

    def summary(self) -> str:
        lines = [f"ReAct Trace ({self.total_steps} steps, terminated by: {self.terminated_by})"]
        for s in self.steps:
            lines.append(f"\n  Step {s.step_number}")
            lines.append(f"    Thought    : {s.thought}")
            lines.append(f"    Action     : {s.action}")
            lines.append(f"    Observation: {s.observation[:120]}...")
        return "\n".join(lines)


class BaseAgent(ABC):
    """
    Abstract base for all supply chain agents.

    Each subclass must implement:
        - agent_id   (str property)
        - agent_name (str property)
        - description(str property)
        - system_prompt() -> str
        - process_query(query, context, data) -> str
    """

    MAX_HISTORY = 10      # keep last N conversation turns per agent

    def __init__(self, groq_client, rag_pipeline, data: Dict[str, Any]):
        """
        Args:
            groq_client:  Initialised GroqClient instance.
            rag_pipeline: Initialised RAGPipeline instance.
            data:         Full supply chain dataset dict.
        """
        self._groq    = groq_client
        self._rag     = rag_pipeline
        self._data    = data
        self._history: List[AgentMessage] = []
        logger.info(f"Agent initialised: {self.agent_name} ({self.agent_id})")

    # ── Abstract interface ───────────────────────────────────────────────────

    @property
    @abstractmethod
    def agent_id(self) -> str: ...

    @property
    @abstractmethod
    def agent_name(self) -> str: ...

    @property
    @abstractmethod
    def description(self) -> str: ...

    @abstractmethod
    def system_prompt(self) -> str:
        """Return the agent-specific system prompt (without RAG context)."""
        ...

    @abstractmethod
    def process_query(
        self,
        query: str,
        rag_context: str,
        data: Dict[str, Any],
    ) -> str:
        """
        Build the final user message to send to the LLM, augmented with
        rag_context and any structured data the agent wants to include.
        """
        ...

    # ── Public run() method ──────────────────────────────────────────────────

    def run(self, query: str, top_k_rag: int = 6) -> AgentResponse:
        """
        Execute the agent pipeline:
          1. Retrieve RAG context relevant to this agent type.
          2. Build augmented user message.
          3. Call Groq LLM with conversation history.
          4. Store to history and return AgentResponse.

        Args:
            query:      The user's natural-language question or task.
            top_k_rag:  How many RAG chunks to retrieve.

        Returns:
            AgentResponse with the answer, context used, and metadata.
        """
        if not query or not query.strip():
            return AgentResponse(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                query=query,
                answer="",
                context_used=[],
                confidence="low",
                error="Query cannot be empty.",
            )

        # ── Step 1: RAG retrieval ────────────────────────────────────────────
        rag_chunks: List[Dict[str, Any]] = []
        rag_context = ""
        try:
            if self._rag and self._rag.is_ready:
                rag_chunks  = self._rag.retrieve_for_agent(query, self.agent_id, top_k=top_k_rag)
                rag_context = self._rag.engine.format_context(rag_chunks, max_chars=2500)
            else:
                logger.warning(f"[{self.agent_id}] RAG pipeline not ready — skipping context retrieval.")
                rag_context = "RAG context unavailable."
        except Exception as e:
            logger.error(f"[{self.agent_id}] RAG retrieval error: {e}")
            rag_context = f"RAG retrieval failed: {e}"

        # ── Step 2: Build augmented message ─────────────────────────────────
        try:
            augmented_message = self.process_query(query, rag_context, self._data)
        except Exception as e:
            logger.error(f"[{self.agent_id}] process_query error: {e}")
            return AgentResponse(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                query=query,
                answer="",
                context_used=rag_chunks,
                confidence="low",
                error=f"Failed to prepare query: {e}",
            )

        # ── Step 3: Build conversation messages ─────────────────────────────
        messages = self._build_messages(augmented_message)

        # ── Step 4: Call Groq ────────────────────────────────────────────────
        try:
            answer = self._groq.chat(
                messages=messages,
                system_prompt=self.system_prompt(),
            )
            confidence = self._estimate_confidence(answer, rag_chunks)
        except Exception as e:
            logger.error(f"[{self.agent_id}] Groq call failed: {e}")
            return AgentResponse(
                agent_id=self.agent_id,
                agent_name=self.agent_name,
                query=query,
                answer="",
                context_used=rag_chunks,
                confidence="low",
                error=str(e),
            )

        # ── Step 5: Update history ───────────────────────────────────────────
        self._history.append(AgentMessage("user",      query,  agent_id=self.agent_id))
        self._history.append(AgentMessage("assistant", answer, agent_id=self.agent_id))
        if len(self._history) > self.MAX_HISTORY * 2:
            self._history = self._history[-(self.MAX_HISTORY * 2):]

        return AgentResponse(
            agent_id=self.agent_id,
            agent_name=self.agent_name,
            query=query,
            answer=answer,
            context_used=rag_chunks,
            confidence=confidence,
            metadata={"rag_chunks": len(rag_chunks)},
        )

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _build_messages(self, current_message: str) -> List[Dict[str, str]]:
        """Build the message list including trimmed conversation history."""
        messages = []
        # Add last N turns of history (not the system prompt — that's separate)
        for msg in self._history[-(self.MAX_HISTORY * 2):]:
            if msg.role in ("user", "assistant"):
                messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": current_message})
        return messages

    def _estimate_confidence(
        self, answer: str, rag_chunks: List[Dict[str, Any]]
    ) -> str:
        """Heuristically estimate confidence based on RAG score and answer length."""
        if not rag_chunks:
            return "low"
        avg_score = sum(c.get("score", 0) for c in rag_chunks) / len(rag_chunks)
        if avg_score > 0.75 and len(answer) > 100:
            return "high"
        if avg_score > 0.55:
            return "medium"
        return "low"

    def clear_history(self) -> None:
        """Reset conversation memory."""
        self._history.clear()
        logger.info(f"[{self.agent_id}] Conversation history cleared.")

    def __repr__(self) -> str:
        return f"<{self.agent_name} id={self.agent_id}>"
