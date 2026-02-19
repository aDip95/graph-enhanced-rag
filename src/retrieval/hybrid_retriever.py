"""Hybrid retriever combining vector search and graph traversal.

Implements a two-stage retrieval pipeline:
1. Dense retrieval via Qdrant (semantic similarity)
2. Graph-enhanced retrieval via Neo4j (structural context)
3. Reranking and fusion of both result sets
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from loguru import logger

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, PointStruct, VectorParams,
        Filter, FieldCondition, MatchValue,
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False
    logger.warning("qdrant-client not installed; using mock vector store")

from src.graph.neo4j_client import Neo4jClient


@dataclass
class Document:
    """A document in the knowledge base."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: Optional[list[float]] = None


@dataclass
class RetrievalResult:
    """A single retrieval result with provenance."""

    document: Document
    score: float
    source: str  # "vector", "graph", "hybrid"
    graph_context: Optional[str] = None  # additional context from graph


@dataclass
class HybridRetrieverConfig:
    """Configuration for the hybrid retriever."""

    qdrant_url: str = field(default_factory=lambda: os.getenv("QDRANT_URL", "http://localhost:6333"))
    qdrant_api_key: Optional[str] = field(default_factory=lambda: os.getenv("QDRANT_API_KEY"))
    collection_name: str = "financial_reports"
    embedding_dim: int = 384  # all-MiniLM-L6-v2
    vector_top_k: int = 10
    graph_hops: int = 2
    vector_weight: float = 0.6
    graph_weight: float = 0.4
    rerank_top_k: int = 5


class EmbeddingModel:
    """Wrapper for sentence-transformers embedding model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self) -> None:
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
                logger.info(f"Loaded embedding model: {self.model_name}")
            except ImportError:
                logger.warning("sentence-transformers not installed; using random embeddings")
                self._model = "mock"

    def encode(self, texts: list[str]) -> np.ndarray:
        """Encode texts to dense vectors.

        Args:
            texts: Input texts.

        Returns:
            Array of shape (len(texts), embedding_dim).
        """
        self._load()
        if self._model == "mock":
            rng = np.random.default_rng(42)
            return rng.standard_normal((len(texts), 384)).astype(np.float32)
        return self._model.encode(texts, normalize_embeddings=True)

    def encode_single(self, text: str) -> list[float]:
        """Encode a single text."""
        return self.encode([text])[0].tolist()


class HybridRetriever:
    """Combines Qdrant dense retrieval with Neo4j graph traversal.

    The retriever performs:
    1. Vector search in Qdrant for semantically similar documents
    2. Entity extraction from the query to find graph starting points
    3. Graph traversal in Neo4j to find structurally related entities
    4. Fusion and reranking of both result sets
    """

    def __init__(
        self,
        neo4j_client: Neo4jClient,
        config: Optional[HybridRetrieverConfig] = None,
        mock_qdrant: bool = False,
    ) -> None:
        """Initialize hybrid retriever.

        Args:
            neo4j_client: Neo4j client for graph operations.
            config: Retriever configuration.
            mock_qdrant: If True, use in-memory Qdrant mock.
        """
        self.config = config or HybridRetrieverConfig()
        self.neo4j = neo4j_client
        self.embedding_model = EmbeddingModel()
        self.mock_qdrant = mock_qdrant or not QDRANT_AVAILABLE

        # Document store (for mock mode and metadata)
        self._documents: dict[str, Document] = {}

        # Initialize Qdrant
        if self.mock_qdrant:
            self._mock_vectors: dict[str, list[float]] = {}
            logger.info("Hybrid retriever initialized (mock Qdrant)")
        else:
            try:
                if self.config.qdrant_api_key:
                    self.qdrant = QdrantClient(
                        url=self.config.qdrant_url,
                        api_key=self.config.qdrant_api_key,
                    )
                else:
                    self.qdrant = QdrantClient(url=self.config.qdrant_url)
                logger.info(f"Connected to Qdrant at {self.config.qdrant_url}")
            except Exception as e:
                logger.warning(f"Qdrant connection failed ({e}); using mock mode")
                self.mock_qdrant = True
                self._mock_vectors = {}

    def create_collection(self) -> None:
        """Create the Qdrant collection if it doesn't exist."""
        if self.mock_qdrant:
            logger.info("Mock collection created")
            return

        collections = [c.name for c in self.qdrant.get_collections().collections]
        if self.config.collection_name not in collections:
            self.qdrant.create_collection(
                collection_name=self.config.collection_name,
                vectors_config=VectorParams(
                    size=self.config.embedding_dim,
                    distance=Distance.COSINE,
                ),
            )
            logger.info(f"Created collection: {self.config.collection_name}")

    def index_documents(self, documents: list[Document]) -> int:
        """Index documents into Qdrant vector store.

        Args:
            documents: List of documents to index.

        Returns:
            Number of documents indexed.
        """
        texts = [doc.text for doc in documents]
        embeddings = self.embedding_model.encode(texts)

        for doc, emb in zip(documents, embeddings):
            doc.embedding = emb.tolist()
            self._documents[doc.id] = doc

        if self.mock_qdrant:
            for doc in documents:
                self._mock_vectors[doc.id] = doc.embedding
            logger.info(f"Indexed {len(documents)} documents (mock)")
            return len(documents)

        points = [
            PointStruct(
                id=idx,
                vector=doc.embedding,
                payload={"doc_id": doc.id, "text": doc.text[:500], **doc.metadata},
            )
            for idx, doc in enumerate(documents)
        ]

        self.qdrant.upsert(
            collection_name=self.config.collection_name,
            points=points,
        )
        logger.info(f"Indexed {len(documents)} documents in Qdrant")
        return len(documents)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        mode: str = "hybrid",
    ) -> list[RetrievalResult]:
        """Retrieve relevant documents using hybrid search.

        Args:
            query: User query string.
            top_k: Number of results to return.
            mode: One of 'vector', 'graph', 'hybrid'.

        Returns:
            Ranked list of RetrievalResult.
        """
        top_k = top_k or self.config.rerank_top_k

        if mode == "vector":
            return self._vector_search(query, top_k)
        elif mode == "graph":
            return self._graph_search(query, top_k)
        else:
            return self._hybrid_search(query, top_k)

    def _vector_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Perform dense vector search via Qdrant."""
        query_embedding = self.embedding_model.encode_single(query)

        if self.mock_qdrant:
            return self._mock_vector_search(query_embedding, top_k)

        results = self.qdrant.search(
            collection_name=self.config.collection_name,
            query_vector=query_embedding,
            limit=top_k,
        )

        retrieval_results: list[RetrievalResult] = []
        for hit in results:
            doc_id = hit.payload.get("doc_id", str(hit.id))
            doc = self._documents.get(doc_id, Document(
                id=doc_id, text=hit.payload.get("text", ""), metadata=hit.payload,
            ))
            retrieval_results.append(RetrievalResult(
                document=doc, score=hit.score, source="vector",
            ))

        return retrieval_results

    def _graph_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Perform graph-enhanced search via Neo4j.

        Extracts entities from query, finds them in the graph,
        traverses neighbors, and returns documents mentioning those entities.
        """
        # Extract entity names from query (simple approach)
        from src.graph.entity_extractor import EntityExtractor
        extractor = EntityExtractor()
        extraction = extractor.extract(query)

        graph_context_parts: list[str] = []
        related_entity_names: set[str] = set()

        for entity in extraction.entities:
            # Try to find this entity in the graph
            for label in ("Person", "Company", "Sector"):
                node = self.neo4j.get_entity(label, entity.name)
                if node:
                    neighbors = self.neo4j.get_neighbors(
                        label, entity.name, hops=self.config.graph_hops,
                    )
                    for neighbor in neighbors:
                        name = neighbor.get("name", "")
                        if name:
                            related_entity_names.add(name.lower())
                            rels = " → ".join(neighbor.get("rel_types", []))
                            graph_context_parts.append(
                                f"{entity.name} --[{rels}]--> {name}"
                            )
                    break

        # Also try with raw entity-like words from query
        import re
        capitalized = re.findall(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b", query)
        for name in capitalized:
            for label in ("Person", "Company", "Sector"):
                node = self.neo4j.get_entity(label, name)
                if node:
                    related_entity_names.add(name.lower())
                    neighbors = self.neo4j.get_neighbors(label, name, hops=self.config.graph_hops)
                    for n in neighbors:
                        n_name = n.get("name", "")
                        if n_name:
                            related_entity_names.add(n_name.lower())

        graph_context = "\n".join(graph_context_parts) if graph_context_parts else ""

        # Score documents based on entity overlap
        results: list[RetrievalResult] = []
        for doc_id, doc in self._documents.items():
            text_lower = doc.text.lower()
            entity_score = sum(
                1.0 for name in related_entity_names if name in text_lower
            )
            if entity_score > 0:
                normalized = entity_score / max(len(related_entity_names), 1)
                results.append(RetrievalResult(
                    document=doc,
                    score=normalized,
                    source="graph",
                    graph_context=graph_context,
                ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def _hybrid_search(self, query: str, top_k: int) -> list[RetrievalResult]:
        """Combine vector and graph search with weighted fusion."""
        vector_results = self._vector_search(query, self.config.vector_top_k)
        graph_results = self._graph_search(query, self.config.vector_top_k)

        # Score fusion
        doc_scores: dict[str, dict[str, Any]] = {}

        for r in vector_results:
            doc_scores[r.document.id] = {
                "document": r.document,
                "vector_score": r.score,
                "graph_score": 0.0,
                "graph_context": None,
            }

        for r in graph_results:
            if r.document.id in doc_scores:
                doc_scores[r.document.id]["graph_score"] = r.score
                doc_scores[r.document.id]["graph_context"] = r.graph_context
            else:
                doc_scores[r.document.id] = {
                    "document": r.document,
                    "vector_score": 0.0,
                    "graph_score": r.score,
                    "graph_context": r.graph_context,
                }

        # Weighted combination
        results: list[RetrievalResult] = []
        for doc_id, scores in doc_scores.items():
            hybrid_score = (
                self.config.vector_weight * scores["vector_score"]
                + self.config.graph_weight * scores["graph_score"]
            )
            results.append(RetrievalResult(
                document=scores["document"],
                score=hybrid_score,
                source="hybrid",
                graph_context=scores["graph_context"],
            ))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def _mock_vector_search(
        self, query_embedding: list[float], top_k: int
    ) -> list[RetrievalResult]:
        """Mock vector search using cosine similarity."""
        query_vec = np.array(query_embedding)
        scores: list[tuple[str, float]] = []

        for doc_id, vec in self._mock_vectors.items():
            doc_vec = np.array(vec)
            cos_sim = float(
                np.dot(query_vec, doc_vec)
                / (np.linalg.norm(query_vec) * np.linalg.norm(doc_vec) + 1e-8)
            )
            scores.append((doc_id, cos_sim))

        scores.sort(key=lambda x: x[1], reverse=True)

        results: list[RetrievalResult] = []
        for doc_id, score in scores[:top_k]:
            doc = self._documents.get(doc_id)
            if doc:
                results.append(RetrievalResult(document=doc, score=score, source="vector"))

        return results
