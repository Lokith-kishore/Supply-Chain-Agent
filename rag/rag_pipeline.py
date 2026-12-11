"""
RAG Pipeline
Orchestrates: index build/load → query embedding → retrieval → context injection.
Used by all agents to augment their prompts with relevant supply-chain data.
"""

import logging
from typing import List, Dict, Any, Optional

from .embeddings import EmbeddingEngine, DocumentChunker

logger = logging.getLogger(__name__)


class RAGPipeline:
    """
    Central RAG pipeline that:
    1. Builds (or loads) the FAISS vector index from the mock dataset.
    2. Exposes a `retrieve()` method agents call before each LLM query.
    3. Provides formatted context strings ready to drop into system prompts.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.engine  = EmbeddingEngine(model_name=model_name)
        self.chunker = DocumentChunker()
        self._ready  = False

    # ── Initialisation ───────────────────────────────────────────────────────

    def initialize(self, data: Dict[str, Any], force_rebuild: bool = False) -> None:
        """
        Load index from disk or build fresh from `data`.

        Args:
            data:          Full dataset dict returned by get_all_data().
            force_rebuild: If True, always rebuild even if a cached index exists.
        """
        if not force_rebuild:
            loaded = self.engine.load_index()
            if loaded:
                self._ready = True
                logger.info("RAG pipeline ready (loaded from cache).")
                return

        logger.info("Building RAG index from dataset …")
        try:
            chunks = self.chunker.build_all_chunks(data)
            self.engine.build_index(chunks)
            self.engine.save_index()
            self._ready = True
            logger.info("RAG pipeline ready (fresh build).")
        except Exception as e:
            raise RuntimeError(f"RAG pipeline initialisation failed: {e}") from e

    def _check_ready(self) -> None:
        if not self._ready:
            raise RuntimeError(
                "RAG pipeline not initialised. Call initialize() before retrieving."
            )

    # ── Retrieval ────────────────────────────────────────────────────────────

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        filter_category: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-k relevant chunks for a query.

        Args:
            query:           Natural-language question or task description.
            top_k:           Number of chunks to return.
            filter_category: Restrict to a specific data category.

        Returns:
            List of chunk dicts each with a 'score' field.
        """
        self._check_ready()
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")
        return self.engine.search(query, top_k=top_k, filter_category=filter_category)

    def retrieve_for_agent(
        self,
        query: str,
        agent_type: str,
        top_k: int = 6,
    ) -> List[Dict[str, Any]]:
        """
        Smart retrieval that combines agent-specific and broad context.

        Each agent type has a primary category and secondary categories.
        Returns a blended result list, sorted by score.
        """
        self._check_ready()

        # Define each agent's primary and supplementary categories
        agent_category_map: Dict[str, Dict] = {
            "inventory":  {"primary": "inventory",      "secondary": ["product", "knowledge_base"]},
            "supplier":   {"primary": "supplier",       "secondary": ["product", "knowledge_base"]},
            "logistics":  {"primary": "logistics",      "secondary": ["order",   "knowledge_base"]},
            "order":      {"primary": "order",          "secondary": ["inventory","supplier", "knowledge_base"]},
            "analytics":  {"primary": "knowledge_base", "secondary": ["inventory","order", "logistics"]},
            "orchestrator":{"primary": None,            "secondary": None},  # broad search
        }

        config = agent_category_map.get(agent_type, {"primary": None, "secondary": None})

        if config["primary"] is None:
            # Broad multi-category search
            return self.engine.search_multi_category(query, top_k_per_category=2)

        seen, results = set(), []
        # Primary: fetch top_k from agent's domain
        primary_results = self.engine.search(
            query, top_k=top_k, filter_category=config["primary"]
        )
        for r in primary_results:
            seen.add(r["chunk_id"])
            results.append(r)

        # Secondary: fill remaining slots from supplementary categories
        remaining = max(0, top_k - len(results))
        if remaining > 0 and config["secondary"]:
            per_cat = max(1, remaining // len(config["secondary"]))
            for cat in config["secondary"]:
                for r in self.engine.search(query, top_k=per_cat, filter_category=cat):
                    if r["chunk_id"] not in seen:
                        seen.add(r["chunk_id"])
                        results.append(r)

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]

    def get_context_string(
        self,
        query: str,
        agent_type: str = "orchestrator",
        top_k: int = 6,
        max_chars: int = 3000,
    ) -> str:
        """
        Convenience method: retrieve chunks and format them as a context string.
        This string is injected directly into agent system prompts.
        """
        self._check_ready()
        chunks = self.retrieve_for_agent(query, agent_type, top_k)
        return self.engine.format_context(chunks, max_chars=max_chars)

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def total_chunks(self) -> int:
        """Number of vectors in the index."""
        if self.engine.index is None:
            return 0
        return self.engine.index.ntotal
