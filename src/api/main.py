"""FastAPI service for Graph-Enhanced RAG system.

Provides REST endpoints for querying the hybrid RAG pipeline
with both vector and graph-based retrieval.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException
from loguru import logger
from pydantic import BaseModel, Field

from src.graph.neo4j_client import Neo4jClient
from src.retrieval.hybrid_retriever import HybridRetriever, HybridRetrieverConfig
from src.llm.chain import GraphRAGChain, RAGConfig


# ── Schemas ──────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """Request schema for RAG query."""
    query: str = Field(..., min_length=3, max_length=2000, description="User question")
    mode: str = Field(default="hybrid", pattern="^(vector|graph|hybrid)$")
    top_k: int = Field(default=5, ge=1, le=20)

    model_config = {"json_schema_extra": {
        "examples": [{"query": "Who is the CEO of TechVision Corp?", "mode": "hybrid", "top_k": 5}]
    }}


class QueryResponse(BaseModel):
    """Response schema for RAG query."""
    query: str
    answer: str
    query_type: str
    confidence: float
    citations: list[str]
    graph_context: str
    num_docs_retrieved: int
    retrieval_mode: str
    latency_ms: float


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    neo4j_connected: bool
    qdrant_connected: bool
    documents_indexed: int
    graph_nodes: int
    uptime_seconds: float


class IndexStatus(BaseModel):
    """Status of the document index."""
    documents_count: int
    graph_nodes: int
    graph_relationships: int


# ── Application ──────────────────────────────────────────────

_start_time: float = 0.0
_chain: Optional[GraphRAGChain] = None
_neo4j: Optional[Neo4jClient] = None
_retriever: Optional[HybridRetriever] = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application startup and shutdown."""
    global _start_time, _chain, _neo4j, _retriever

    _start_time = time.time()
    logger.info("Starting Graph-Enhanced RAG API...")

    # Initialize Neo4j (mock mode for demo)
    _neo4j = Neo4jClient(mock=True)

    # Initialize retriever
    _retriever = HybridRetriever(
        neo4j_client=_neo4j,
        config=HybridRetrieverConfig(),
        mock_qdrant=True,
    )
    _retriever.create_collection()

    # Initialize RAG chain
    _chain = GraphRAGChain(retriever=_retriever)

    logger.info("RAG pipeline initialized")
    yield

    # Shutdown
    if _neo4j:
        _neo4j.close()
    logger.info("Shutting down")


app = FastAPI(
    title="Graph-Enhanced RAG API",
    description=(
        "Enterprise RAG system combining Qdrant vector search with "
        "Neo4j knowledge graph traversal for financial document analysis."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check with component status."""
    graph_stats = _neo4j.get_graph_stats() if _neo4j else {}
    return HealthResponse(
        status="healthy" if _chain else "degraded",
        neo4j_connected=_neo4j is not None,
        qdrant_connected=_retriever is not None,
        documents_indexed=len(_retriever._documents) if _retriever else 0,
        graph_nodes=graph_stats.get("node_count", 0),
        uptime_seconds=round(time.time() - _start_time, 1),
    )


@app.post("/query", response_model=QueryResponse)
async def query_rag(request: QueryRequest) -> QueryResponse:
    """Execute a RAG query against the knowledge base.

    Combines vector retrieval (Qdrant) with graph traversal (Neo4j)
    to produce grounded, context-rich answers.
    """
    if not _chain:
        raise HTTPException(status_code=503, detail="RAG pipeline not initialized")

    start = time.time()

    # Override retrieval mode if specified
    _retriever.config.vector_weight = 0.6 if request.mode == "hybrid" else (1.0 if request.mode == "vector" else 0.0)
    _retriever.config.graph_weight = 0.4 if request.mode == "hybrid" else (0.0 if request.mode == "vector" else 1.0)

    try:
        result = _chain.query(request.query)
    except Exception as e:
        logger.error(f"Query failed: {e}")
        raise HTTPException(status_code=500, detail=f"Query processing failed: {str(e)}")

    latency = (time.time() - start) * 1000

    return QueryResponse(
        query=result["query"],
        answer=result["answer"],
        query_type=result["query_type"],
        confidence=result["confidence"],
        citations=result["citations"],
        graph_context=result.get("graph_context", ""),
        num_docs_retrieved=result["num_docs_retrieved"],
        retrieval_mode=result["retrieval_mode"],
        latency_ms=round(latency, 1),
    )


@app.get("/index/status", response_model=IndexStatus)
async def index_status() -> IndexStatus:
    """Get current index statistics."""
    graph_stats = _neo4j.get_graph_stats() if _neo4j else {}
    return IndexStatus(
        documents_count=len(_retriever._documents) if _retriever else 0,
        graph_nodes=graph_stats.get("node_count", 0),
        graph_relationships=graph_stats.get("relationship_count", 0),
    )
