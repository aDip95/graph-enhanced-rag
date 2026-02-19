"""Entity and relationship extraction from text.

Uses SpaCy NER as primary extractor with optional LLM-based
extraction for complex relationships not caught by NER.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import Any, Optional

from loguru import logger

try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    logger.warning("spacy not installed; using regex fallback")


@dataclass
class Entity:
    """Extracted entity."""

    name: str
    label: str  # PERSON, ORG, SECTOR, etc.
    source_text: str = ""
    confidence: float = 1.0


@dataclass
class Relationship:
    """Extracted relationship between entities."""

    source: str
    source_label: str
    target: str
    target_label: str
    rel_type: str  # CEO_OF, IN_SECTOR, SUBSIDIARY_OF, etc.
    confidence: float = 1.0


@dataclass
class ExtractionResult:
    """Result of entity and relationship extraction."""

    entities: list[Entity] = field(default_factory=list)
    relationships: list[Relationship] = field(default_factory=list)
    raw_text: str = ""


class EntityExtractor:
    """Extract entities and relationships from financial text.

    Uses SpaCy NER for entity detection and pattern matching
    for relationship extraction. Optionally uses LLM for
    complex cases.
    """

    # Patterns for relationship extraction
    CEO_PATTERNS = [
        r"(?P<person>[A-Z][a-z]+ [A-Z][a-z]+)\s*(?:,\s*)?(?:is|serves as|was appointed|became)\s+(?:the\s+)?(?:CEO|Chief Executive Officer|Chairman|CFO|CTO|COO|President)\s+(?:of|at)\s+(?P<company>[A-Z][\w\s&]+?)(?:\.|,|\s+and|\s+since|\s+in)",
        r"(?P<company>[A-Z][\w\s&]+?)(?:'s|,\s+whose)\s+(?:CEO|Chief Executive Officer|Chairman|President)\s+(?:is|was)\s+(?P<person>[A-Z][a-z]+ [A-Z][a-z]+)",
        r"(?P<person>[A-Z][a-z]+ [A-Z][a-z]+)\s*,\s*CEO\s+of\s+(?P<company>[A-Z][\w\s&]+?)(?:\.|,)",
    ]

    SUBSIDIARY_PATTERNS = [
        r"(?P<subsidiary>[A-Z][\w\s&]+?)\s+(?:is a|is the)\s+(?:wholly[- ]owned\s+)?subsidiary\s+of\s+(?P<parent>[A-Z][\w\s&]+?)(?:\.|,)",
        r"(?P<parent>[A-Z][\w\s&]+?)\s+(?:owns|acquired|controls)\s+(?P<subsidiary>[A-Z][\w\s&]+?)(?:\.|,)",
    ]

    SECTOR_PATTERNS = [
        r"(?P<company>[A-Z][\w\s&]+?)\s+(?:operates in|is a leading|is a major player in|specializes in)\s+(?:the\s+)?(?P<sector>[\w\s&]+?)(?:\s+sector|\s+industry|\s+market)(?:\.|,)",
    ]

    def __init__(self, spacy_model: str = "en_core_web_sm", use_llm: bool = False) -> None:
        """Initialize extractor.

        Args:
            spacy_model: SpaCy model name.
            use_llm: Whether to use LLM for complex extraction.
        """
        self.nlp = None
        self.use_llm = use_llm

        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load(spacy_model)
                logger.info(f"Loaded SpaCy model: {spacy_model}")
            except OSError:
                logger.warning(f"SpaCy model {spacy_model} not found. Using regex only.")

    def extract(self, text: str) -> ExtractionResult:
        """Extract entities and relationships from text.

        Args:
            text: Input text (financial report, article, etc.).

        Returns:
            ExtractionResult with entities and relationships.
        """
        result = ExtractionResult(raw_text=text)

        # Step 1: SpaCy NER
        ner_entities = self._extract_ner(text)
        result.entities.extend(ner_entities)

        # Step 2: Pattern-based relationship extraction
        relationships = self._extract_relationships_regex(text)
        result.relationships.extend(relationships)

        # Step 3: Add entities from relationships that NER missed
        entity_names = {e.name for e in result.entities}
        for rel in relationships:
            if rel.source not in entity_names:
                result.entities.append(Entity(name=rel.source, label=rel.source_label))
                entity_names.add(rel.source)
            if rel.target not in entity_names:
                result.entities.append(Entity(name=rel.target, label=rel.target_label))
                entity_names.add(rel.target)

        # Step 4: Optional LLM extraction
        if self.use_llm:
            llm_result = self._extract_with_llm(text)
            result.entities.extend(llm_result.entities)
            result.relationships.extend(llm_result.relationships)

        # Deduplicate
        result.entities = self._deduplicate_entities(result.entities)
        result.relationships = self._deduplicate_relationships(result.relationships)

        logger.info(
            f"Extracted {len(result.entities)} entities, "
            f"{len(result.relationships)} relationships"
        )
        return result

    def extract_batch(self, texts: list[str]) -> list[ExtractionResult]:
        """Extract from multiple texts.

        Args:
            texts: List of input texts.

        Returns:
            List of ExtractionResult objects.
        """
        return [self.extract(text) for text in texts]

    def _extract_ner(self, text: str) -> list[Entity]:
        """Extract entities using SpaCy NER."""
        entities: list[Entity] = []

        if self.nlp:
            doc = self.nlp(text)
            for ent in doc.ents:
                if ent.label_ in ("PERSON", "ORG", "GPE", "MONEY", "DATE", "PERCENT"):
                    label = self._map_spacy_label(ent.label_)
                    entities.append(Entity(
                        name=ent.text.strip(),
                        label=label,
                        source_text=ent.sent.text if ent.sent else text[:200],
                    ))
        else:
            # Regex fallback for organizations
            org_pattern = r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s+(?:Corp|Inc|Ltd|Group|Holdings|Capital|Partners|Technologies|Systems|Global))\b"
            for match in re.finditer(org_pattern, text):
                entities.append(Entity(name=match.group(1), label="Company"))

            # Regex fallback for persons
            person_pattern = r"\b([A-Z][a-z]{2,}\s+[A-Z][a-z]{2,})\b"
            for match in re.finditer(person_pattern, text):
                name = match.group(1)
                if not any(w in name for w in ("The", "This", "That", "January", "February")):
                    entities.append(Entity(name=name, label="Person"))

        return entities

    def _extract_relationships_regex(self, text: str) -> list[Relationship]:
        """Extract relationships using regex patterns."""
        relationships: list[Relationship] = []

        # CEO/executive relationships
        for pattern in self.CEO_PATTERNS:
            for match in re.finditer(pattern, text):
                groups = match.groupdict()
                relationships.append(Relationship(
                    source=groups["person"].strip(),
                    source_label="Person",
                    target=groups["company"].strip(),
                    target_label="Company",
                    rel_type="CEO_OF",
                    confidence=0.85,
                ))

        # Subsidiary relationships
        for pattern in self.SUBSIDIARY_PATTERNS:
            for match in re.finditer(pattern, text):
                groups = match.groupdict()
                relationships.append(Relationship(
                    source=groups["subsidiary"].strip(),
                    source_label="Company",
                    target=groups["parent"].strip(),
                    target_label="Company",
                    rel_type="SUBSIDIARY_OF",
                    confidence=0.80,
                ))

        # Sector relationships
        for pattern in self.SECTOR_PATTERNS:
            for match in re.finditer(pattern, text):
                groups = match.groupdict()
                relationships.append(Relationship(
                    source=groups["company"].strip(),
                    source_label="Company",
                    target=groups["sector"].strip(),
                    target_label="Sector",
                    rel_type="IN_SECTOR",
                    confidence=0.75,
                ))

        return relationships

    def _extract_with_llm(self, text: str) -> ExtractionResult:
        """Extract entities and relationships using LLM.

        Falls back gracefully if no API key is configured.
        """
        result = ExtractionResult(raw_text=text)
        api_key = os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENAI_API_KEY")

        if not api_key:
            logger.debug("No LLM API key configured, skipping LLM extraction")
            return result

        try:
            import anthropic

            client = anthropic.Anthropic()
            prompt = (
                "Extract all entities (Person, Company, Sector) and relationships "
                "(CEO_OF, SUBSIDIARY_OF, IN_SECTOR, PARTNER_OF) from this text. "
                "Return as JSON: {\"entities\": [{\"name\": ..., \"label\": ...}], "
                "\"relationships\": [{\"source\": ..., \"source_label\": ..., "
                "\"target\": ..., \"target_label\": ..., \"rel_type\": ...}]}\n\n"
                f"Text: {text[:2000]}"
            )

            response = client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=1000,
                messages=[{"role": "user", "content": prompt}],
            )

            import json
            content = response.content[0].text
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                for e in data.get("entities", []):
                    result.entities.append(Entity(name=e["name"], label=e["label"], confidence=0.9))
                for r in data.get("relationships", []):
                    result.relationships.append(Relationship(
                        source=r["source"], source_label=r["source_label"],
                        target=r["target"], target_label=r["target_label"],
                        rel_type=r["rel_type"], confidence=0.9,
                    ))
        except Exception as e:
            logger.debug(f"LLM extraction failed: {e}")

        return result

    @staticmethod
    def _map_spacy_label(label: str) -> str:
        """Map SpaCy NER label to our schema."""
        mapping = {
            "PERSON": "Person",
            "ORG": "Company",
            "GPE": "Location",
            "MONEY": "Amount",
            "DATE": "Date",
            "PERCENT": "Percentage",
        }
        return mapping.get(label, label)

    @staticmethod
    def _deduplicate_entities(entities: list[Entity]) -> list[Entity]:
        """Deduplicate entities by name, keeping highest confidence."""
        seen: dict[str, Entity] = {}
        for e in entities:
            key = e.name.lower().strip()
            if key not in seen or e.confidence > seen[key].confidence:
                seen[key] = e
        return list(seen.values())

    @staticmethod
    def _deduplicate_relationships(relationships: list[Relationship]) -> list[Relationship]:
        """Deduplicate relationships."""
        seen: set[str] = set()
        unique: list[Relationship] = []
        for r in relationships:
            key = f"{r.source}|{r.rel_type}|{r.target}".lower()
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique
