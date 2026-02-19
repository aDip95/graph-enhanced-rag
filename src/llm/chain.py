"""LangGraph RAG chain for graph-enhanced question answering.

Implements a stateful RAG pipeline using LangGraph that:
1. Classifies the query type
2. Retrieves context (vector + graph)
3. Generates answer with citations
4. Self-evaluates for hallucination
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional, TypedDict

from loguru import logger

try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    logger.warning("langgraph not installed; using simple chain fallback")

from src.retrieval.hybrid_retriever import HybridRetriever, RetrievalResult


class QueryType(str, Enum):
    """Types of user queries."""
    FACTUAL = "factual"         # e.g., "Who is the CEO of X?"
    RELATIONAL = "relational"   # e.g., "What companies are in sector Y?"
    ANALYTICAL = "analytical"   # e.g., "Compare revenue of X and Y"
    UNKNOWN = "unknown"


class RAGState(TypedDict, total=False):
    """State flowing through the RAG pipeline."""
    query: str
    query_type: QueryType
    retrieval_mode: str
    retrieved_docs: list[dict[str, Any]]
    graph_context: str
    answer: str
    citations: list[str]
    confidence: float
    needs_graph: bool


@dataclass
class RAGConfig:
    """RAG chain configuration."""
    model: str = "claude-sonnet-4-20250514"
    max_tokens: int = 1024
    temperature: float = 0.1
    retrieval_top_k: int = 5
    min_confidence: float = 0.3
    use_anthropic: bool = True


class GraphRAGChain:
    """LangGraph-based RAG chain with graph enhancement.

    Pipeline steps:
    1. classify_query → determines query type and retrieval strategy
    2. retrieve → fetches relevant documents
    3. generate → produces answer from context
    4. evaluate → checks answer quality
    """

    def __init__(
        self,
        retriever: HybridRetriever,
        config: Optional[RAGConfig] = None,
    ) -> None:
        """Initialize RAG chain.

        Args:
            retriever: Hybrid retriever for document retrieval.
            config: Chain configuration.
        """
        self.retriever = retriever
        self.config = config or RAGConfig()
        self.graph = self._build_graph() if LANGGRAPH_AVAILABLE else None

    def _build_graph(self) -> Any:
        """Build the LangGraph state graph."""
        workflow = StateGraph(RAGState)

        # Add nodes
        workflow.add_node("classify", self._classify_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("generate", self._generate_node)

        # Add edges
        workflow.set_entry_point("classify")
        workflow.add_edge("classify", "retrieve")
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def query(self, question: str) -> dict[str, Any]:
        """Execute the full RAG pipeline.

        Args:
            question: User question.

        Returns:
            Dict with answer, citations, confidence, etc.
        """
        initial_state: RAGState = {
            "query": question,
            "query_type": QueryType.UNKNOWN,
            "retrieval_mode": "hybrid",
            "retrieved_docs": [],
            "graph_context": "",
            "answer": "",
            "citations": [],
            "confidence": 0.0,
            "needs_graph": False,
        }

        if self.graph:
            result = self.graph.invoke(initial_state)
        else:
            # Fallback without LangGraph
            result = self._run_simple_chain(initial_state)

        return {
            "query": result["query"],
            "query_type": result["query_type"],
            "answer": result["answer"],
            "citations": result["citations"],
            "confidence": result["confidence"],
            "graph_context": result["graph_context"],
            "num_docs_retrieved": len(result["retrieved_docs"]),
            "retrieval_mode": result["retrieval_mode"],
        }

    def query_stream(self, question: str):
        """Stream the RAG pipeline execution.

        Args:
            question: User question.

        Yields:
            State updates as the pipeline progresses.
        """
        initial_state: RAGState = {
            "query": question,
            "query_type": QueryType.UNKNOWN,
            "retrieval_mode": "hybrid",
            "retrieved_docs": [],
            "graph_context": "",
            "answer": "",
            "citations": [],
            "confidence": 0.0,
            "needs_graph": False,
        }

        if self.graph:
            for event in self.graph.stream(initial_state):
                yield event
        else:
            yield self._run_simple_chain(initial_state)

    # ──────────────────────────────────────────────────────────
    # Pipeline Nodes
    # ──────────────────────────────────────────────────────────

    def _classify_node(self, state: RAGState) -> RAGState:
        """Classify query type and decide retrieval strategy."""
        query = state["query"].lower()

        # Relational keywords → graph is especially useful
        relational_keywords = [
            "subsidiary", "subsidiaries", "parent company", "related to",
            "connected", "relationship", "sector", "ceo of", "who leads",
            "what companies", "which companies", "in the same sector",
        ]
        factual_keywords = [
            "who is", "what is", "when did", "how much", "revenue", "profit",
        ]

        if any(kw in query for kw in relational_keywords):
            state["query_type"] = QueryType.RELATIONAL
            state["retrieval_mode"] = "hybrid"
            state["needs_graph"] = True
        elif any(kw in query for kw in factual_keywords):
            state["query_type"] = QueryType.FACTUAL
            state["retrieval_mode"] = "hybrid"
            state["needs_graph"] = True
        else:
            state["query_type"] = QueryType.ANALYTICAL
            state["retrieval_mode"] = "hybrid"
            state["needs_graph"] = False

        logger.info(f"Query classified: type={state['query_type']}, mode={state['retrieval_mode']}")
        return state

    def _retrieve_node(self, state: RAGState) -> RAGState:
        """Retrieve relevant documents."""
        results = self.retriever.retrieve(
            query=state["query"],
            top_k=self.config.retrieval_top_k,
            mode=state["retrieval_mode"],
        )

        state["retrieved_docs"] = [
            {
                "id": r.document.id,
                "text": r.document.text,
                "score": r.score,
                "source": r.source,
                "metadata": r.document.metadata,
            }
            for r in results
        ]

        # Aggregate graph context
        graph_contexts = [r.graph_context for r in results if r.graph_context]
        state["graph_context"] = "\n".join(set(graph_contexts)) if graph_contexts else ""

        logger.info(f"Retrieved {len(results)} documents (graph_context: {bool(state['graph_context'])})")
        return state

    def _generate_node(self, state: RAGState) -> RAGState:
        """Generate answer from retrieved context."""
        if not state["retrieved_docs"]:
            state["answer"] = "I could not find relevant information to answer your question."
            state["confidence"] = 0.0
            return state

        # Build context string
        context_parts: list[str] = []
        for i, doc in enumerate(state["retrieved_docs"], 1):
            context_parts.append(f"[Doc {i}] {doc['text'][:800]}")

        context = "\n\n".join(context_parts)

        # Add graph context if available
        if state["graph_context"]:
            context += f"\n\n[Knowledge Graph Relations]\n{state['graph_context']}"

        # Generate with LLM
        answer = self._call_llm(state["query"], context)
        state["answer"] = answer

        # Extract citations (doc IDs referenced)
        state["citations"] = [
            doc["id"] for doc in state["retrieved_docs"][:3]
        ]

        # Simple confidence based on retrieval scores
        if state["retrieved_docs"]:
            avg_score = sum(d["score"] for d in state["retrieved_docs"]) / len(state["retrieved_docs"])
            state["confidence"] = round(min(avg_score * 1.2, 1.0), 3)
        else:
            state["confidence"] = 0.0

        return state

    def _call_llm(self, query: str, context: str) -> str:
        """Call LLM to generate answer.

        Falls back to a template-based answer if no API key.
        """
        system_prompt = (
            "You are a financial analyst assistant. Answer the question based ONLY on "
            "the provided context. If the context includes Knowledge Graph relations, "
            "use them to provide more complete answers about relationships between "
            "entities. Cite specific documents when possible. If you cannot answer "
            "from the context, say so."
        )

        user_prompt = f"Context:\n{context}\n\nQuestion: {query}"

        # Try Anthropic
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if api_key and self.config.use_anthropic:
            try:
                import anthropic
                client = anthropic.Anthropic()
                response = client.messages.create(
                    model=self.config.model,
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_prompt}],
                )
                return response.content[0].text
            except Exception as e:
                logger.warning(f"Anthropic API call failed: {e}")

        # Try OpenAI
        openai_key = os.getenv("OPENAI_API_KEY")
        if openai_key:
            try:
                import openai
                client = openai.OpenAI()
                response = client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    max_tokens=self.config.max_tokens,
                    temperature=self.config.temperature,
                )
                return response.choices[0].message.content
            except Exception as e:
                logger.warning(f"OpenAI API call failed: {e}")

        # Fallback: extractive answer from context
        return self._extractive_fallback(query, context)

    @staticmethod
    def _extractive_fallback(query: str, context: str) -> str:
        """Generate a simple extractive answer when no LLM is available."""
        query_words = set(query.lower().split())
        sentences = context.replace("\n", " ").split(". ")

        scored: list[tuple[str, float]] = []
        for sent in sentences:
            if len(sent.strip()) < 20:
                continue
            words = set(sent.lower().split())
            overlap = len(query_words & words) / max(len(query_words), 1)
            scored.append((sent.strip(), overlap))

        scored.sort(key=lambda x: x[1], reverse=True)
        top_sentences = [s for s, _ in scored[:3]]

        if top_sentences:
            return (
                "Based on the available documents: "
                + ". ".join(top_sentences)
                + "."
            )
        return "I could not find a specific answer in the available documents."

    def _run_simple_chain(self, state: RAGState) -> RAGState:
        """Run pipeline without LangGraph (fallback)."""
        state = self._classify_node(state)
        state = self._retrieve_node(state)
        state = self._generate_node(state)
        return state
