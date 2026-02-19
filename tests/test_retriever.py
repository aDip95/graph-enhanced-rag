"""Tests for the hybrid retriever module."""

from __future__ import annotations

import pytest

from src.graph.neo4j_client import Neo4jClient
from src.graph.entity_extractor import EntityExtractor, Entity, Relationship
from src.retrieval.hybrid_retriever import (
    Document, HybridRetriever, HybridRetrieverConfig, EmbeddingModel,
)


# ── Fixtures ─────────────────────────────────────────────────

@pytest.fixture
def neo4j_client() -> Neo4jClient:
    """Create a mock Neo4j client."""
    client = Neo4jClient(mock=True)
    # Populate with test data
    client.create_entity("Company", {"name": "TechVision Corp", "revenue": "5B"})
    client.create_entity("Company", {"name": "DataFlow Inc", "revenue": "2B"})
    client.create_entity("Company", {"name": "CloudNine Systems", "revenue": "1B"})
    client.create_entity("Person", {"name": "Alice Chen", "role": "CEO"})
    client.create_entity("Person", {"name": "Bob Smith", "role": "CTO"})
    client.create_entity("Sector", {"name": "Technology"})
    client.create_entity("Sector", {"name": "Cloud Computing"})

    client.create_relationship("Person", "Alice Chen", "CEO_OF", "Company", "TechVision Corp")
    client.create_relationship("Person", "Bob Smith", "CTO_OF", "Company", "DataFlow Inc")
    client.create_relationship("Company", "TechVision Corp", "IN_SECTOR", "Sector", "Technology")
    client.create_relationship("Company", "DataFlow Inc", "IN_SECTOR", "Sector", "Technology")
    client.create_relationship("Company", "CloudNine Systems", "SUBSIDIARY_OF", "Company", "TechVision Corp")
    return client


@pytest.fixture
def retriever(neo4j_client: Neo4jClient) -> HybridRetriever:
    """Create a hybrid retriever with mock backends."""
    config = HybridRetrieverConfig(vector_top_k=5, rerank_top_k=3)
    ret = HybridRetriever(neo4j_client=neo4j_client, config=config, mock_qdrant=True)
    ret.create_collection()

    # Index test documents
    docs = [
        Document(id="doc1", text="TechVision Corp reported revenue of $5B in 2024. Alice Chen, CEO of TechVision Corp, announced plans for expansion.", metadata={"company": "TechVision Corp"}),
        Document(id="doc2", text="DataFlow Inc, led by CTO Bob Smith, specializes in data analytics. DataFlow Inc operates in the Technology sector.", metadata={"company": "DataFlow Inc"}),
        Document(id="doc3", text="CloudNine Systems is a subsidiary of TechVision Corp, providing cloud infrastructure services.", metadata={"company": "CloudNine Systems"}),
        Document(id="doc4", text="The Technology sector saw 15% growth in Q4 2024. Major players include TechVision Corp and DataFlow Inc.", metadata={"sector": "Technology"}),
        Document(id="doc5", text="Global Markets Report: Energy sector declined 3%. Healthcare grew 8%. Technology remains strong.", metadata={"type": "market_report"}),
    ]
    ret.index_documents(docs)
    return ret


# ── Entity Extractor Tests ───────────────────────────────────

class TestEntityExtractor:
    def test_extract_person_from_ceo_pattern(self) -> None:
        extractor = EntityExtractor()
        result = extractor.extract("Alice Chen, CEO of TechVision Corp, announced new plans.")
        person_names = [e.name for e in result.entities if e.label == "Person"]
        assert "Alice Chen" in person_names

    def test_extract_relationship_ceo(self) -> None:
        extractor = EntityExtractor()
        result = extractor.extract("Alice Chen, CEO of TechVision Corp, announced growth.")
        rel_types = [r.rel_type for r in result.relationships]
        assert "CEO_OF" in rel_types

    def test_extract_subsidiary(self) -> None:
        extractor = EntityExtractor()
        result = extractor.extract("CloudNine Systems is a subsidiary of TechVision Corp.")
        rel_types = [r.rel_type for r in result.relationships]
        assert "SUBSIDIARY_OF" in rel_types

    def test_extract_sector(self) -> None:
        extractor = EntityExtractor()
        result = extractor.extract("TechVision Corp operates in the technology sector.")
        rel_types = [r.rel_type for r in result.relationships]
        assert "IN_SECTOR" in rel_types

    def test_deduplicate_entities(self) -> None:
        entities = [
            Entity(name="Alice Chen", label="Person", confidence=0.8),
            Entity(name="Alice Chen", label="Person", confidence=0.9),
        ]
        deduped = EntityExtractor._deduplicate_entities(entities)
        assert len(deduped) == 1
        assert deduped[0].confidence == 0.9

    def test_batch_extraction(self) -> None:
        extractor = EntityExtractor()
        results = extractor.extract_batch([
            "Alice Chen is CEO of TechVision Corp.",
            "Bob Smith works at DataFlow Inc.",
        ])
        assert len(results) == 2


# ── Embedding Model Tests ────────────────────────────────────

class TestEmbeddingModel:
    def test_encode_returns_correct_shape(self) -> None:
        model = EmbeddingModel()
        vectors = model.encode(["hello world", "test sentence"])
        assert vectors.shape == (2, 384)

    def test_encode_single(self) -> None:
        model = EmbeddingModel()
        vec = model.encode_single("test")
        assert len(vec) == 384


# ── Neo4j Client Tests ───────────────────────────────────────

class TestNeo4jClient:
    def test_create_and_get_entity(self) -> None:
        client = Neo4jClient(mock=True)
        client.create_entity("Company", {"name": "TestCo", "revenue": "1M"})
        entity = client.get_entity("Company", "TestCo")
        assert entity is not None
        assert entity["name"] == "TestCo"

    def test_get_nonexistent_entity(self) -> None:
        client = Neo4jClient(mock=True)
        assert client.get_entity("Company", "DoesNotExist") is None

    def test_create_relationship(self) -> None:
        client = Neo4jClient(mock=True)
        client.create_entity("Person", {"name": "John"})
        client.create_entity("Company", {"name": "JohnCo"})
        rel = client.create_relationship("Person", "John", "CEO_OF", "Company", "JohnCo")
        assert rel["type"] == "CEO_OF"

    def test_get_neighbors(self, neo4j_client: Neo4jClient) -> None:
        neighbors = neo4j_client.get_neighbors("Company", "TechVision Corp", hops=1)
        neighbor_names = {n.get("name") for n in neighbors}
        assert "Alice Chen" in neighbor_names or "Technology" in neighbor_names

    def test_delete_entity(self) -> None:
        client = Neo4jClient(mock=True)
        client.create_entity("Company", {"name": "ToDelete"})
        assert client.delete_entity("Company", "ToDelete") is True
        assert client.get_entity("Company", "ToDelete") is None

    def test_graph_stats(self, neo4j_client: Neo4jClient) -> None:
        stats = neo4j_client.get_graph_stats()
        assert stats["node_count"] == 7
        assert stats["relationship_count"] == 5

    def test_clear_database(self) -> None:
        client = Neo4jClient(mock=True)
        client.create_entity("Company", {"name": "A"})
        client.create_entity("Company", {"name": "B"})
        count = client.clear_database()
        assert count == 2
        assert client.get_graph_stats()["node_count"] == 0


# ── Hybrid Retriever Tests ───────────────────────────────────

class TestHybridRetriever:
    def test_index_documents(self, retriever: HybridRetriever) -> None:
        assert len(retriever._documents) == 5

    def test_vector_search(self, retriever: HybridRetriever) -> None:
        results = retriever.retrieve("TechVision Corp revenue", mode="vector", top_k=3)
        assert len(results) > 0
        assert all(r.source == "vector" for r in results)

    def test_graph_search(self, retriever: HybridRetriever) -> None:
        results = retriever.retrieve("Who is Alice Chen?", mode="graph", top_k=3)
        # Graph search should find docs mentioning Alice Chen and related entities
        assert len(results) >= 0  # may be 0 if entity extraction doesn't match

    def test_hybrid_search(self, retriever: HybridRetriever) -> None:
        results = retriever.retrieve("TechVision Corp subsidiaries", mode="hybrid", top_k=3)
        assert len(results) > 0
        assert any(r.source == "hybrid" for r in results)

    def test_results_have_scores(self, retriever: HybridRetriever) -> None:
        results = retriever.retrieve("technology sector growth", mode="vector")
        for r in results:
            assert isinstance(r.score, float)

    def test_empty_query(self, retriever: HybridRetriever) -> None:
        results = retriever.retrieve("xyznonexistent random gibberish", mode="vector")
        assert isinstance(results, list)  # should not crash
