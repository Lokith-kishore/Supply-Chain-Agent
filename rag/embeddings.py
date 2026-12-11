"""
Embedding Engine
Uses sentence-transformers to convert text into dense vector embeddings,
then stores and retrieves them via a FAISS index.
"""

import os
import json
import pickle
import logging
from typing import List, Dict, Any, Tuple
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ── Optional heavy imports (graceful degradation on missing deps) ──────────────
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("sentence-transformers not installed. Run: pip install sentence-transformers")

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logger.warning("faiss-cpu not installed. Run: pip install faiss-cpu")


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

DEFAULT_MODEL   = "all-MiniLM-L6-v2"   # 384-dim, fast, good quality
VECTOR_STORE_DIR = Path(__file__).parent.parent / "vector_store"
INDEX_FILE      = VECTOR_STORE_DIR / "faiss.index"
METADATA_FILE   = VECTOR_STORE_DIR / "metadata.pkl"


# ─────────────────────────────────────────────────────────────────────────────
# Document Chunker
# ─────────────────────────────────────────────────────────────────────────────

class DocumentChunker:
    """Splits supply-chain records and KB docs into embeddable text chunks."""

    @staticmethod
    def chunk_knowledge_base(kb_docs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert raw KB documents into chunks with metadata.

        Note: all KB chunks are stored with category='knowledge_base' so the
        RAG pipeline can filter on this category. The original document topic
        (e.g. 'inventory', 'risk') is preserved in 'subcategory'.
        """
        chunks = []
        for doc in kb_docs:
            # Simple sentence-aware split at ~400 chars
            text      = doc["content"]
            sentences = text.replace(". ", ".|").split("|")
            chunk_text, char_count = [], 0
            chunk_idx = 0
            for sentence in sentences:
                if char_count + len(sentence) > 400 and chunk_text:
                    chunks.append({
                        "chunk_id":   f"{doc['doc_id']}_c{chunk_idx}",
                        "source":     doc["doc_id"],
                        "title":      doc["title"],
                        "category":   "knowledge_base",
                        "subcategory": doc["category"],
                        "text":       " ".join(chunk_text).strip(),
                        "type":       "knowledge_base",
                    })
                    chunk_text, char_count, chunk_idx = [], 0, chunk_idx + 1
                chunk_text.append(sentence)
                char_count += len(sentence)
            if chunk_text:
                chunks.append({
                    "chunk_id":   f"{doc['doc_id']}_c{chunk_idx}",
                    "source":     doc["doc_id"],
                    "title":      doc["title"],
                    "category":   "knowledge_base",
                    "subcategory": doc["category"],
                    "text":       " ".join(chunk_text).strip(),
                    "type":       "knowledge_base",
                })
        return chunks

    @staticmethod
    def chunk_suppliers(suppliers: Dict) -> List[Dict[str, Any]]:
        chunks = []
        for sid, s in suppliers.items():
            text = (
                f"Supplier {s.name} (ID: {sid}) is located in {s.city}, {s.country}. "
                f"They supply categories: {', '.join(s.categories)}. "
                f"Reliability score: {s.reliability_score:.2f}. "
                f"Average lead time: {s.avg_lead_time_days} days. "
                f"Payment terms: {s.payment_terms}. "
                f"Certifications: {', '.join(s.certifications)}. "
                f"Status: {'Active' if s.active else 'Inactive'}. "
                f"Contact: {s.contact_email}."
            )
            chunks.append({
                "chunk_id": f"SUP_{sid}",
                "source":   sid,
                "title":    f"Supplier: {s.name}",
                "category": "supplier",
                "text":     text,
                "type":     "supplier",
            })
        return chunks

    @staticmethod
    def chunk_products(products: Dict) -> List[Dict[str, Any]]:
        chunks = []
        for pid, p in products.items():
            text = (
                f"Product {p.name} (ID: {pid}, SKU: {p.sku}) belongs to category "
                f"{p.category} / {p.subcategory}. "
                f"Unit: {p.unit}. Cost: ${p.unit_cost:.2f}, Price: ${p.unit_price:.2f}. "
                f"Weight: {p.weight_kg} kg. Supplied by: {p.supplier_id}. "
                f"Reorder point: {p.reorder_point} units, Reorder quantity: {p.reorder_quantity} units. "
                f"{'Shelf life: ' + str(p.shelf_life_days) + ' days.' if p.shelf_life_days else 'Non-perishable.'} "
                f"{'HAZARDOUS MATERIAL.' if p.hazmat else ''}"
            )
            chunks.append({
                "chunk_id": f"PRD_{pid}",
                "source":   pid,
                "title":    f"Product: {p.name}",
                "category": "product",
                "text":     text.strip(),
                "type":     "product",
            })
        return chunks

    @staticmethod
    def chunk_inventory(inventory: Dict, products: Dict, warehouses: Dict) -> List[Dict[str, Any]]:
        chunks = []
        for rid, rec in inventory.items():
            product   = products.get(rec.product_id)
            warehouse = warehouses.get(rec.warehouse_id)
            p_name = product.name if product else rec.product_id
            w_name = warehouse.name if warehouse else rec.warehouse_id
            available = rec.quantity_on_hand - rec.quantity_reserved
            reorder_alert = ""
            if product and rec.quantity_on_hand <= product.reorder_point:
                reorder_alert = " WARNING: Stock is at or below reorder point."
            expiry_note = f" Expiry date: {rec.expiry_date}." if rec.expiry_date else ""
            text = (
                f"Inventory record {rid}: {p_name} at {w_name}. "
                f"On hand: {rec.quantity_on_hand}, Reserved: {rec.quantity_reserved}, "
                f"In transit: {rec.quantity_in_transit}, Available: {available}. "
                f"Last updated: {rec.last_updated}.{expiry_note}{reorder_alert}"
            )
            chunks.append({
                "chunk_id": f"INV_{rid}",
                "source":   rid,
                "title":    f"Inventory: {p_name} @ {w_name}",
                "category": "inventory",
                "text":     text,
                "type":     "inventory",
            })
        return chunks

    @staticmethod
    def chunk_orders(orders: Dict, products: Dict) -> List[Dict[str, Any]]:
        chunks = []
        for oid, o in orders.items():
            product_map = {p.product_id: p for p in products.values()}
            item_desc = "; ".join(
                f"{product_map.get(i['product_id'], type('x', (), {'name': i['product_id']})()).name} "
                f"x{i['quantity']} @ ${i['unit_price']}"
                for i in o.items
            )
            delay_note = f" Delay note: {o.notes}." if o.notes else ""
            text = (
                f"Order {oid} ({o.order_type}) – Status: {o.status}, Priority: {o.priority}. "
                f"Created: {o.created_date}, Expected: {o.expected_date}. "
                f"Warehouse: {o.warehouse_id}. Total value: ${o.total_value:,.2f}. "
                f"Items: {item_desc}.{delay_note}"
            )
            chunks.append({
                "chunk_id": f"ORD_{oid}",
                "source":   oid,
                "title":    f"Order: {oid} ({o.order_type})",
                "category": "order",
                "text":     text,
                "type":     "order",
            })
        return chunks

    @staticmethod
    def chunk_logistics(logistics: Dict) -> List[Dict[str, Any]]:
        chunks = []
        for shid, l in logistics.items():
            delay_note = f" Delay reason: {l.delay_reason}." if l.delay_reason else ""
            text = (
                f"Shipment {shid} for order {l.order_id}: {l.origin} → {l.destination} "
                f"via {l.carrier} ({l.mode}). Tracking: {l.tracking_number}. "
                f"Status: {l.status}. Departed: {l.departure_date}, ETA: {l.estimated_arrival}. "
                f"Weight: {l.weight_kg} kg, Freight cost: ${l.freight_cost:.2f}.{delay_note}"
            )
            chunks.append({
                "chunk_id": f"SHP_{shid}",
                "source":   shid,
                "title":    f"Shipment: {shid}",
                "category": "logistics",
                "text":     text,
                "type":     "logistics",
            })
        return chunks

    def build_all_chunks(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Build all chunks from the complete dataset."""
        chunks = []
        chunks.extend(self.chunk_knowledge_base(data["knowledge_base"]))
        chunks.extend(self.chunk_suppliers(data["suppliers"]))
        chunks.extend(self.chunk_products(data["products"]))
        chunks.extend(self.chunk_inventory(data["inventory"], data["products"], data["warehouses"]))
        chunks.extend(self.chunk_orders(data["orders"], data["products"]))
        chunks.extend(self.chunk_logistics(data["logistics"]))
        logger.info(f"Built {len(chunks)} chunks from dataset.")
        return chunks


# ─────────────────────────────────────────────────────────────────────────────
# Embedding Engine
# ─────────────────────────────────────────────────────────────────────────────

class EmbeddingEngine:
    """
    Wraps sentence-transformers + FAISS for:
    - Encoding text chunks into dense vectors
    - Persisting the FAISS index to disk
    - Similarity search (top-k retrieval)
    """

    def __init__(self, model_name: str = DEFAULT_MODEL):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise RuntimeError(
                "sentence-transformers is required. Install with: pip install sentence-transformers"
            )
        if not FAISS_AVAILABLE:
            raise RuntimeError(
                "faiss-cpu is required. Install with: pip install faiss-cpu"
            )
        logger.info(f"Loading embedding model: {model_name}")
        try:
            self.model      = SentenceTransformer(model_name)
            self.model_name = model_name
            # get_embedding_dimension() is the current API;
            # fall back to the legacy name for older sentence-transformers versions.
            get_dim = getattr(
                self.model, "get_embedding_dimension",
                getattr(self.model, "get_sentence_embedding_dimension", None)
            )
            if get_dim is None:
                raise RuntimeError("Cannot determine embedding dimension from model.")
            self.dimension = get_dim()
        except Exception as e:
            raise RuntimeError(f"Failed to load embedding model '{model_name}': {e}") from e

        self.index:    "faiss.Index | None" = None
        self.metadata: List[Dict[str, Any]] = []
        VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)

    # ── Encoding ────────────────────────────────────────────────────────────

    def encode(self, texts: List[str]) -> np.ndarray:
        """Encode a list of strings into L2-normalised float32 vectors."""
        if not texts:
            raise ValueError("Cannot encode an empty list of texts.")
        try:
            embeddings = self.model.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True,   # cosine sim = dot product after normalisation
            )
            return embeddings.astype(np.float32)
        except Exception as e:
            raise RuntimeError(f"Embedding encoding failed: {e}") from e

    # ── Index Management ────────────────────────────────────────────────────

    def build_index(self, chunks: List[Dict[str, Any]]) -> None:
        """Build a FAISS index from a list of chunk dicts (each must have 'text')."""
        if not chunks:
            raise ValueError("No chunks provided to build the index.")

        texts = [c["text"] for c in chunks]
        logger.info(f"Encoding {len(texts)} chunks …")
        embeddings = self.encode(texts)

        # Inner-product index (cosine similarity after L2 normalisation)
        self.index    = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)
        self.metadata = chunks
        logger.info(f"FAISS index built with {self.index.ntotal} vectors (dim={self.dimension}).")

    def save_index(self) -> None:
        """Persist the FAISS index and metadata to disk."""
        if self.index is None:
            raise RuntimeError("No index to save. Call build_index() first.")
        try:
            faiss.write_index(self.index, str(INDEX_FILE))
            with open(METADATA_FILE, "wb") as f:
                pickle.dump(self.metadata, f)
            logger.info(f"Index saved to {INDEX_FILE}")
        except Exception as e:
            raise RuntimeError(f"Failed to save FAISS index: {e}") from e

    def load_index(self) -> bool:
        """Load a previously saved index from disk. Returns True on success."""
        if not INDEX_FILE.exists() or not METADATA_FILE.exists():
            logger.info("No saved index found — will build fresh.")
            return False
        try:
            self.index = faiss.read_index(str(INDEX_FILE))
            with open(METADATA_FILE, "rb") as f:
                self.metadata = pickle.load(f)
            logger.info(f"Loaded FAISS index: {self.index.ntotal} vectors.")
            return True
        except Exception as e:
            logger.warning(f"Failed to load saved index ({e}). Rebuilding …")
            return False

    # ── Retrieval ───────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        filter_category: str | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve the top-k most relevant chunks for a query.

        Args:
            query:           Natural-language query string.
            top_k:           Number of results to return.
            filter_category: Optional category to restrict results
                             ('inventory','supplier','logistics','order',
                              'product','knowledge_base','analytics').

        Returns:
            List of chunk dicts augmented with a 'score' field.
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() or load_index() first.")
        if not query.strip():
            raise ValueError("Query string cannot be empty.")

        try:
            query_vec = self.encode([query])          # shape (1, dim)
            # Fetch more candidates if filtering to avoid empty results
            fetch_k  = top_k * 4 if filter_category else top_k
            fetch_k  = min(fetch_k, self.index.ntotal)

            scores, indices = self.index.search(query_vec, fetch_k)
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:                            # FAISS padding
                    continue
                chunk = dict(self.metadata[idx])
                chunk["score"] = float(score)
                if filter_category and chunk.get("category") != filter_category:
                    continue
                results.append(chunk)
                if len(results) >= top_k:
                    break
            return results
        except Exception as e:
            raise RuntimeError(f"FAISS search failed: {e}") from e

    def search_multi_category(
        self,
        query: str,
        top_k_per_category: int = 2,
        categories: List[str] | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve results from multiple categories to give agents broad context.
        Returns up to top_k_per_category results per category, deduplicated.
        """
        all_cats = categories or [
            "knowledge_base", "inventory", "supplier",
            "logistics", "order", "product",
        ]
        seen_ids = set()
        results  = []
        for cat in all_cats:
            cat_results = self.search(query, top_k=top_k_per_category, filter_category=cat)
            for r in cat_results:
                if r["chunk_id"] not in seen_ids:
                    seen_ids.add(r["chunk_id"])
                    results.append(r)
        # Sort globally by score
        results.sort(key=lambda x: x["score"], reverse=True)
        return results

    def format_context(self, chunks: List[Dict[str, Any]], max_chars: int = 3000) -> str:
        """
        Format retrieved chunks into a clean context string for LLM prompts.
        Truncates to max_chars to stay within token budget.
        """
        if not chunks:
            return "No relevant context found."

        lines = []
        total = 0
        for i, c in enumerate(chunks, 1):
            header = f"[{i}] {c['title']} (score: {c['score']:.3f})"
            body   = c["text"]
            entry  = f"{header}\n{body}\n"
            if total + len(entry) > max_chars:
                remaining = max_chars - total
                if remaining > 80:
                    lines.append(entry[:remaining] + "…")
                break
            lines.append(entry)
            total += len(entry)
        return "\n".join(lines)
