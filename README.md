# 🏭 Supply Chain Management AI Agent System

A production-grade multi-agent AI system for supply chain management, powered by **Groq LLM**, **RAG (Retrieval-Augmented Generation)**, and a **FAISS vector store** with sentence-transformer embeddings.

---

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────────────────────┐
│              ORCHESTRATOR                    │
│  ┌─────────────┐   ┌──────────────────────┐ │
│  │ Keyword     │──▶│  LLM Intent Router   │ │
│  │ Pre-filter  │   │  (Groq llama3-8b)    │ │
│  └─────────────┘   └──────────────────────┘ │
│              │                               │
│   Dispatches to 1–4 Specialized Agents       │
└─────────────────────────────────────────────┘
        │           │           │           │
        ▼           ▼           ▼           ▼
  ┌──────────┐ ┌──────────┐ ┌──────────┐ ┌──────────┐
  │Inventory │ │Supplier  │ │Logistics │ │  Order   │
  │  Agent   │ │  Agent   │ │  Agent   │ │  Agent   │
  └──────────┘ └──────────┘ └──────────┘ └──────────┘
        │           │           │           │
        └───────────┴───────────┴───────────┘
                         │
                         ▼
                ┌─────────────────┐
                │  RAG Pipeline   │
                │  FAISS Index    │
                │  (embeddings)   │
                └─────────────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ LLM Synthesis   │
                │ (Groq llama3)   │
                └─────────────────┘
                         │
                         ▼
                   Final Answer
```

---

## Features

| Feature | Details |
|---|---|
| **Multi-Agent** | 5 specialized agents + orchestrator |
| **RAG** | FAISS vector store, cosine similarity, per-agent category routing |
| **Embeddings** | `all-MiniLM-L6-v2` (384-dim, sentence-transformers) |
| **LLM** | Groq API — `openai/gpt-oss-20b` (fast) / `openai/gpt-oss-120b` (quality) |
| **Mock Dataset** | 8 suppliers, 20 products, 28 inventory records, 12 orders, 9 shipments |
| **Error Handling** | Retry with backoff, structured error classification, graceful degradation |
| **CLI** | Rich terminal UI, interactive chat, single-query, demo modes |

---

## Quick Start

### 1. Install dependencies

```bash
cd supply_chain_agent
pip install -r requirements.txt
```

### 2. Set your Groq API key

```bash
cp .env.example .env
# Edit .env and paste your key:
# GROQ_API_KEY=gsk_...
```

Get a free key at [https://console.groq.com](https://console.groq.com)

### 3. Run

```bash
# Interactive chat (recommended for first run)
python main.py

# Single query
python main.py --query "Which products need reordering urgently?"

# Run demo queries
python main.py --demo

# Force rebuild the vector index
python main.py --rebuild-index

# Show session stats
python main.py --demo --stats

# Verbose logging
python main.py --verbose
```

---

## Agents

### 🏪 Inventory Agent
- Low-stock alerts (items at/below reorder point)
- Near-expiry perishable tracking
- Warehouse utilization analysis
- Availability checks

### 🤝 Supplier Agent
- Reliability scorecard (flags < 0.80 as HIGH RISK)
- Single-source dependency detection
- Certification compliance review
- Procurement policy guidance

### 🚚 Logistics Agent
- Real-time shipment tracking
- Delay root-cause analysis
- Freight mode recommendations (air/sea/road/rail)
- Freight cost analysis by mode

### 📋 Order Agent
- Purchase & sales order status tracking
- Inventory validation for active sales orders
- Critical priority order escalation
- Workflow state management

### 📊 Analytics Agent
- Live KPI dashboard (on-time rate, inventory value, freight cost, etc.)
- Supplier performance benchmarking
- Anomaly and trend detection
- Executive-level recommendations

### 🎯 Orchestrator
- 2-stage routing: keyword pre-filter → LLM confirmation
- Dispatches to 1–4 agents per query
- Synthesizes multi-agent answers into unified response
- Session audit log & token usage tracking

---

## Example Queries

```
"Which products are below their reorder point?"
"What is the status of delayed shipment SHP005?"
"Evaluate our supplier risk exposure"
"Give me the full KPI dashboard"
"Can we fulfil sales order SO006 from WH006?"
"Which warehouses are near capacity?"
"What are our highest freight costs this period?"
"Flag any near-expiry items in cold storage"
```

---

## Project Structure

```
supply_chain_agent/
├── main.py                    # CLI entry point
├── requirements.txt
├── .env.example
├── data/
│   ├── mock_data.py           # Full mock supply chain dataset
│   └── __init__.py
├── rag/
│   ├── embeddings.py          # Sentence-transformers + FAISS engine
│   ├── rag_pipeline.py        # RAG orchestration pipeline
│   └── __init__.py
├── agents/
│   ├── base_agent.py          # Abstract base with RAG + Groq integration
│   ├── inventory_agent.py
│   ├── supplier_agent.py
│   ├── logistics_agent.py
│   ├── order_agent.py
│   ├── analytics_agent.py
│   ├── orchestrator.py        # Multi-agent coordinator
│   └── __init__.py
├── utils/
│   ├── groq_client.py         # Groq API wrapper with retry logic
│   ├── error_handler.py       # Error classification & validation
│   └── __init__.py
└── vector_store/              # Auto-created: FAISS index cache
    ├── faiss.index
    └── metadata.pkl
```

---

## Error Handling

The system handles all error categories gracefully:

| Error | Handling |
|---|---|
| Missing API key | Clear message + setup instructions |
| Rate limit (429) | Exponential backoff, up to 3 retries |
| Network timeout | Auto-retry with backoff |
| Missing packages | Named `pip install` command |
| RAG not ready | Auto-rebuild on next startup |
| Agent failure | Fallback to other agents + concatenated response |
| Synthesis failure | Graceful degradation to per-agent outputs |

All errors are logged to `supply_chain_agent.log`.
