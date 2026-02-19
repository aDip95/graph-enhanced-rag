# Graph-Enhanced RAG System

[![CI](https://github.com/yourusername/graph-enhanced-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/yourusername/graph-enhanced-rag/actions)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> Enterprise RAG system combining Qdrant vector search with Neo4j knowledge graph traversal for financial document analysis. Graph-enhanced retrieval outperforms vector-only on relational queries.

## Results

| Metric | Vector-Only | Graph-Enhanced | Improvement |
|--------|------------|----------------|-------------|
| Context Recall | ~0.40 | ~0.65 | **+62%** |
| Faithfulness | ~0.60 | ~0.65 | **+8%** |
| Answer Relevancy | ~0.50 | ~0.55 | **+10%** |

Graph-enhanced RAG shows the largest improvement on **relational queries** — questions about corporate structure, subsidiaries, and sector membership.

## Architecture

```mermaid
graph LR
    Q[User Query] --> CL[Query Classifier]
    CL --> VS[Qdrant Vector Search]
    CL --> GS[Neo4j Graph Traversal]
    VS --> RF[Result Fusion & Reranking]
    GS --> RF
    RF --> LLM[LLM Generation]
    LLM --> A[Answer + Citations]

    subgraph Ingestion Pipeline
        D[Documents] --> EE[SpaCy Entity Extractor]
        EE --> KG[Neo4j Knowledge Graph]
        D --> EMB[Sentence Transformers]
        EMB --> QD[Qdrant Vectors]
    end
```

## Quickstart

```bash
# 1. Clone and install
git clone https://github.com/yourusername/graph-enhanced-rag.git
cd graph-enhanced-rag
pip install -r requirements.txt

# 2. Run API (mock mode — no Neo4j/Qdrant needed)
uvicorn src.api.main:app --reload

# 3. Query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Who is the CEO of TechVision Corp?", "mode": "hybrid"}'

# 4. Run tests
pytest tests/ --cov=src

# 5. Full demo (in notebooks/)
jupyter notebook notebooks/demo_end_to_end.ipynb
```

## With Docker (full stack)

```bash
cp .env.example .env
# Edit .env with your API keys
docker compose -f docker/docker-compose.yml up --build
```

This starts the RAG API + Neo4j + Qdrant.

## Repository Structure

```
graph-enhanced-rag/
├── src/
│   ├── graph/
│   │   ├── neo4j_client.py        # Neo4j connection + CRUD + mock mode
│   │   └── entity_extractor.py    # SpaCy NER + regex + optional LLM extraction
│   ├── retrieval/
│   │   └── hybrid_retriever.py    # Qdrant dense + Neo4j graph + reranking fusion
│   ├── llm/
│   │   └── chain.py               # LangGraph RAG pipeline with streaming
│   └── api/
│       └── main.py                # FastAPI: POST /query, GET /health
├── tests/
│   ├── test_retriever.py          # 20+ tests for retriever + extractor + neo4j
│   └── test_api.py                # 10 API endpoint tests
├── notebooks/
│   └── demo_end_to_end.ipynb      # Full demo: 50 docs → graph → query → eval
├── docker/
│   ├── Dockerfile
│   └── docker-compose.yml         # API + Neo4j + Qdrant
├── .github/workflows/ci.yml
├── .env.example
├── requirements.txt
└── README.md
```

## Key Design Decisions

1. **Mock mode everywhere**: All components (Neo4j, Qdrant) have in-memory mock modes, so the system runs without any external services for demos and testing.

2. **Hybrid fusion scoring**: `hybrid_score = 0.6 × vector_score + 0.4 × graph_score`. The graph weight can be tuned per query type.

3. **LangGraph pipeline**: Query → Classify → Retrieve → Generate. The classifier detects relational queries and routes them for graph-enhanced retrieval.

4. **Multi-hop traversal**: Graph search supports 1-3 hops, finding entities connected through subsidiaries, sectors, and leadership chains.

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Component health check |
| `POST` | `/query` | RAG query (vector/graph/hybrid) |
| `GET` | `/index/status` | Document and graph statistics |

## Dataset

50 synthetic financial reports covering 10 companies with:
- `Person → CEO_OF → Company` relationships
- `Company → IN_SECTOR → Sector` relationships
- `Company → SUBSIDIARY_OF → Company` relationships

## License

MIT
