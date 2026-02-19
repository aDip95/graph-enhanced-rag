"""Neo4j client for Knowledge Graph operations.

Provides connection management and CRUD operations for entities
and relationships in the RetailCo knowledge graph.
"""

from __future__ import annotations

import os
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Generator, Optional

from loguru import logger

try:
    from neo4j import GraphDatabase, Driver, Session
    NEO4J_AVAILABLE = True
except ImportError:
    NEO4J_AVAILABLE = False
    logger.warning("neo4j driver not installed; using mock mode")


@dataclass
class Neo4jConfig:
    """Neo4j connection configuration."""

    uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", "password"))
    database: str = field(default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j"))


class Neo4jClient:
    """Client for Neo4j Knowledge Graph operations.

    Supports both real Neo4j connections and an in-memory mock mode
    for testing and demo without a running Neo4j instance.
    """

    def __init__(self, config: Optional[Neo4jConfig] = None, mock: bool = False) -> None:
        """Initialize Neo4j client.

        Args:
            config: Connection configuration. Uses env vars if None.
            mock: If True, use in-memory mock instead of real Neo4j.
        """
        self.config = config or Neo4jConfig()
        self.mock = mock or not NEO4J_AVAILABLE
        self._driver: Optional[Any] = None

        # In-memory storage for mock mode
        self._mock_nodes: dict[str, dict[str, Any]] = {}
        self._mock_relationships: list[dict[str, Any]] = []
        self._mock_id_counter: int = 0

        if not self.mock:
            try:
                self._driver = GraphDatabase.driver(
                    self.config.uri,
                    auth=(self.config.user, self.config.password),
                )
                self._driver.verify_connectivity()
                logger.info(f"Connected to Neo4j at {self.config.uri}")
            except Exception as e:
                logger.warning(f"Neo4j connection failed ({e}), falling back to mock mode")
                self.mock = True
        else:
            logger.info("Neo4j client running in mock mode")

    def close(self) -> None:
        """Close the Neo4j driver connection."""
        if self._driver:
            self._driver.close()
            logger.info("Neo4j connection closed")

    @contextmanager
    def session(self) -> Generator[Any, None, None]:
        """Get a Neo4j session context manager."""
        if self.mock:
            yield None
            return
        s = self._driver.session(database=self.config.database)
        try:
            yield s
        finally:
            s.close()

    # ──────────────────────────────────────────────────────────
    # CRUD — Entities (Nodes)
    # ──────────────────────────────────────────────────────────

    def create_entity(
        self, label: str, properties: dict[str, Any]
    ) -> dict[str, Any]:
        """Create a node in the knowledge graph.

        Args:
            label: Node label (e.g., 'Company', 'Person', 'Sector').
            properties: Node properties dict. Must include 'name'.

        Returns:
            Created node as dict with id and properties.
        """
        if self.mock:
            return self._mock_create_entity(label, properties)

        query = f"""
        CREATE (n:{label} $props)
        SET n.created_at = datetime()
        RETURN id(n) AS id, labels(n) AS labels, properties(n) AS props
        """
        with self.session() as session:
            result = session.run(query, props=properties)
            record = result.single()
            node = {"id": record["id"], "labels": record["labels"], **record["props"]}
            logger.debug(f"Created {label}: {properties.get('name', 'unknown')}")
            return node

    def get_entity(self, label: str, name: str) -> Optional[dict[str, Any]]:
        """Retrieve a node by label and name.

        Args:
            label: Node label.
            name: Name property to match.

        Returns:
            Node dict or None if not found.
        """
        if self.mock:
            return self._mock_get_entity(label, name)

        query = f"""
        MATCH (n:{label} {{name: $name}})
        RETURN id(n) AS id, labels(n) AS labels, properties(n) AS props
        """
        with self.session() as session:
            result = session.run(query, name=name)
            record = result.single()
            if record:
                return {"id": record["id"], "labels": record["labels"], **record["props"]}
            return None

    def get_all_entities(self, label: Optional[str] = None) -> list[dict[str, Any]]:
        """Retrieve all nodes, optionally filtered by label.

        Args:
            label: Optional label filter.

        Returns:
            List of node dicts.
        """
        if self.mock:
            return self._mock_get_all_entities(label)

        query = f"MATCH (n{(':' + label) if label else ''}) RETURN id(n) AS id, labels(n) AS labels, properties(n) AS props"
        with self.session() as session:
            result = session.run(query)
            return [{"id": r["id"], "labels": r["labels"], **r["props"]} for r in result]

    def delete_entity(self, label: str, name: str) -> bool:
        """Delete a node by label and name.

        Args:
            label: Node label.
            name: Name property to match.

        Returns:
            True if deleted, False if not found.
        """
        if self.mock:
            return self._mock_delete_entity(label, name)

        query = f"MATCH (n:{label} {{name: $name}}) DETACH DELETE n RETURN count(n) AS cnt"
        with self.session() as session:
            result = session.run(query, name=name)
            cnt = result.single()["cnt"]
            return cnt > 0

    # ──────────────────────────────────────────────────────────
    # CRUD — Relationships
    # ──────────────────────────────────────────────────────────

    def create_relationship(
        self,
        from_label: str,
        from_name: str,
        rel_type: str,
        to_label: str,
        to_name: str,
        properties: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Create a relationship between two nodes.

        Args:
            from_label: Source node label.
            from_name: Source node name.
            rel_type: Relationship type (e.g., 'CEO_OF', 'IN_SECTOR').
            to_label: Target node label.
            to_name: Target node name.
            properties: Optional relationship properties.

        Returns:
            Relationship dict with source, target, type.
        """
        if self.mock:
            return self._mock_create_relationship(
                from_label, from_name, rel_type, to_label, to_name, properties
            )

        props = properties or {}
        query = f"""
        MATCH (a:{from_label} {{name: $from_name}})
        MATCH (b:{to_label} {{name: $to_name}})
        CREATE (a)-[r:{rel_type} $props]->(b)
        RETURN type(r) AS type, a.name AS from_name, b.name AS to_name
        """
        with self.session() as session:
            result = session.run(query, from_name=from_name, to_name=to_name, props=props)
            record = result.single()
            rel = {
                "from": record["from_name"],
                "to": record["to_name"],
                "type": record["type"],
                **props,
            }
            logger.debug(f"Created {rel_type}: {from_name} → {to_name}")
            return rel

    def get_neighbors(
        self, label: str, name: str, rel_type: Optional[str] = None, hops: int = 1
    ) -> list[dict[str, Any]]:
        """Get neighboring nodes via graph traversal.

        Args:
            label: Starting node label.
            name: Starting node name.
            rel_type: Optional relationship type filter.
            hops: Number of hops (1-3).

        Returns:
            List of neighbor node dicts with relationship info.
        """
        hops = min(max(hops, 1), 3)

        if self.mock:
            return self._mock_get_neighbors(label, name, rel_type, hops)

        rel_filter = f":{rel_type}" if rel_type else ""
        query = f"""
        MATCH (start:{label} {{name: $name}})-[r{rel_filter}*1..{hops}]-(neighbor)
        RETURN DISTINCT
            labels(neighbor) AS labels,
            properties(neighbor) AS props,
            [rel IN r | type(rel)] AS rel_types,
            length(r) AS distance
        ORDER BY distance
        """
        with self.session() as session:
            result = session.run(query, name=name)
            return [
                {
                    "labels": r["labels"],
                    "distance": r["distance"],
                    "rel_types": r["rel_types"],
                    **r["props"],
                }
                for r in result
            ]

    def get_path(
        self, from_label: str, from_name: str, to_label: str, to_name: str
    ) -> list[dict[str, Any]]:
        """Find shortest path between two nodes.

        Args:
            from_label: Source node label.
            from_name: Source node name.
            to_label: Target node label.
            to_name: Target node name.

        Returns:
            List of nodes along the path.
        """
        if self.mock:
            return self._mock_get_path(from_label, from_name, to_label, to_name)

        query = f"""
        MATCH p = shortestPath(
            (a:{from_label} {{name: $from_name}})-[*..5]-(b:{to_label} {{name: $to_name}})
        )
        RETURN [n IN nodes(p) | properties(n)] AS path_nodes,
               [r IN relationships(p) | type(r)] AS path_rels
        """
        with self.session() as session:
            result = session.run(query, from_name=from_name, to_name=to_name)
            record = result.single()
            if record:
                return record["path_nodes"]
            return []

    def clear_database(self) -> int:
        """Delete all nodes and relationships.

        Returns:
            Number of nodes deleted.
        """
        if self.mock:
            count = len(self._mock_nodes)
            self._mock_nodes.clear()
            self._mock_relationships.clear()
            return count

        query = "MATCH (n) DETACH DELETE n RETURN count(n) AS cnt"
        with self.session() as session:
            result = session.run(query)
            cnt = result.single()["cnt"]
            logger.info(f"Cleared database: {cnt} nodes deleted")
            return cnt

    def get_graph_stats(self) -> dict[str, Any]:
        """Get graph statistics.

        Returns:
            Dict with node_count, relationship_count, labels.
        """
        if self.mock:
            labels = set()
            for node in self._mock_nodes.values():
                labels.update(node.get("_labels", []))
            return {
                "node_count": len(self._mock_nodes),
                "relationship_count": len(self._mock_relationships),
                "labels": list(labels),
            }

        query = """
        CALL {
            MATCH (n) RETURN count(n) AS node_count
        }
        CALL {
            MATCH ()-[r]->() RETURN count(r) AS rel_count
        }
        CALL {
            MATCH (n) RETURN DISTINCT labels(n) AS label_set
        }
        RETURN node_count, rel_count, collect(label_set) AS all_labels
        """
        with self.session() as session:
            result = session.run(query)
            record = result.single()
            flat_labels = set()
            for label_list in record["all_labels"]:
                flat_labels.update(label_list)
            return {
                "node_count": record["node_count"],
                "relationship_count": record["rel_count"],
                "labels": list(flat_labels),
            }

    # ──────────────────────────────────────────────────────────
    # Mock implementations
    # ──────────────────────────────────────────────────────────

    def _mock_create_entity(self, label: str, properties: dict[str, Any]) -> dict[str, Any]:
        self._mock_id_counter += 1
        node_id = self._mock_id_counter
        key = f"{label}::{properties.get('name', str(node_id))}"
        node = {"id": node_id, "labels": [label], "_labels": [label], **properties}
        self._mock_nodes[key] = node
        return {k: v for k, v in node.items() if not k.startswith("_")}

    def _mock_get_entity(self, label: str, name: str) -> Optional[dict[str, Any]]:
        key = f"{label}::{name}"
        node = self._mock_nodes.get(key)
        if node:
            return {k: v for k, v in node.items() if not k.startswith("_")}
        return None

    def _mock_get_all_entities(self, label: Optional[str] = None) -> list[dict[str, Any]]:
        results = []
        for key, node in self._mock_nodes.items():
            if label is None or label in node.get("_labels", []):
                results.append({k: v for k, v in node.items() if not k.startswith("_")})
        return results

    def _mock_delete_entity(self, label: str, name: str) -> bool:
        key = f"{label}::{name}"
        if key in self._mock_nodes:
            del self._mock_nodes[key]
            self._mock_relationships = [
                r for r in self._mock_relationships
                if r["from_key"] != key and r["to_key"] != key
            ]
            return True
        return False

    def _mock_create_relationship(
        self, from_label: str, from_name: str, rel_type: str,
        to_label: str, to_name: str, properties: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        rel = {
            "from_key": f"{from_label}::{from_name}",
            "to_key": f"{to_label}::{to_name}",
            "from": from_name,
            "to": to_name,
            "type": rel_type,
            **(properties or {}),
        }
        self._mock_relationships.append(rel)
        return {k: v for k, v in rel.items() if not k.endswith("_key")}

    def _mock_get_neighbors(
        self, label: str, name: str, rel_type: Optional[str], hops: int
    ) -> list[dict[str, Any]]:
        start_key = f"{label}::{name}"
        visited: set[str] = {start_key}
        current_keys: set[str] = {start_key}
        results: list[dict[str, Any]] = []

        for hop in range(hops):
            next_keys: set[str] = set()
            for rel in self._mock_relationships:
                if rel_type and rel["type"] != rel_type:
                    continue
                for cur in current_keys:
                    neighbor_key = None
                    if rel["from_key"] == cur:
                        neighbor_key = rel["to_key"]
                    elif rel["to_key"] == cur:
                        neighbor_key = rel["from_key"]

                    if neighbor_key and neighbor_key not in visited:
                        visited.add(neighbor_key)
                        next_keys.add(neighbor_key)
                        node = self._mock_nodes.get(neighbor_key, {})
                        results.append({
                            "labels": node.get("_labels", []),
                            "distance": hop + 1,
                            "rel_types": [rel["type"]],
                            **{k: v for k, v in node.items() if not k.startswith("_")},
                        })
            current_keys = next_keys

        return results

    def _mock_get_path(
        self, from_label: str, from_name: str, to_label: str, to_name: str
    ) -> list[dict[str, Any]]:
        start = self._mock_get_entity(from_label, from_name)
        end = self._mock_get_entity(to_label, to_name)
        if start and end:
            return [start, end]
        return []
