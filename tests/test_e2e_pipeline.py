"""
Reproducible end-to-end pipeline tests using mocks.

These tests do NOT require Ollama, Tavily, Wikipedia, or network access.
They verify that the pipeline stages are wired together correctly and that
each stage's output feeds into the next stage properly.
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.documents import Document

from src.core.config import RAGConfig
from src.core.models import HYBRID, LOCAL, WEB, EvidenceEvaluation
from src.pipeline.rag_pipeline import RAGPipeline
from src.query_translation.query_processor import QueryProcessor
from src.Reranking.freshness import (
    apply_freshness_ranking,
    extract_document_datetime,
    freshness_score,
    rerank_with_freshness,
)
from src.Reranking.reranking import CrossEncoderReranker
from src.retrieval.chroma import ChromaRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.web import WebRetriever
from src.routing.source_routing import parse_route
from src.utils.deduplication import remove_duplicates
from src.utils.evidence import select_evidence, select_hybrid_evidence
from src.utils.sources import classify_source



# Shared fixtures


SAMPLE_DOCS = [
    Document(
        page_content="RAPTOR builds a hierarchical summary tree using clustering.",
        metadata={"source": "raptor", "url": "http://raptor", "date": "2024-06-01"},
    ),
    Document(
        page_content="RAG combines retrieval with generation for grounded answers.",
        metadata={"source": "rag", "url": "http://rag"},
    ),
    Document(
        page_content="ChromaDB is a vector database for similarity search.",
        metadata={"source": "chroma", "url": "http://chroma", "date": "2024-01-15"},
    ),
]

WEB_DOCS = [
    Document(
        page_content="Quantum computing has seen advances in error correction.",
        metadata={"source": "web_search", "url": "http://web1", "published_date": "2024-08-01"},
    ),
    Document(
        page_content="Wikipedia article on quantum computing fundamentals.",
        metadata={"source": "wikipedia", "url": "http://wiki1"},
    ),
]


class FakeRouter:
    def __init__(self, route=LOCAL):
        self._route = route

    def route(self, query):
        return self._route


class FakeQueryProcessor:
    def __init__(self, extra_queries=None):
        self._extra = extra_queries or []

    def process(self, query):
        return [query] + self._extra


class FakeReranker:
    """Assigns decreasing scores based on document position."""
    def rerank(self, query, documents, top_k=None):
        scored = [(doc, 1.0 / (i + 1)) for i, doc in enumerate(documents)]
        k = top_k or len(scored)
        return scored[:k]

    def rerank_documents(self, query, documents, top_k=None):
        return [doc for doc, _ in self.rerank(query, documents, top_k=top_k)]


class FakeGeneration:
    def invoke(self, payload):
        return "This is a generated answer based on the provided context."


class FakeSupportChecker:
    def __init__(self, verdicts=None):
        self.verdicts = list(verdicts or ["YES"])
        self.calls = []

    def check_support_context(self, answer, context, question=None):
        self.calls.append((answer, context, question))
        verdict = self.verdicts.pop(0)
        if isinstance(verdict, Exception):
            raise verdict
        return verdict


class FakeMemory:
    def add_message(self, msg):
        pass


def _build_pipeline(
    route=LOCAL,
    local_docs=None,
    web_docs=None,
    extra_queries=None,
    enable_crag=False,
    enable_self_rag=False,
    enable_long_context=False,
    max_retries=0,
) -> RAGPipeline:
    """Build a fully-mocked RAGPipeline for testing."""
    local_docs = local_docs if local_docs is not None else SAMPLE_DOCS
    web_docs = web_docs if web_docs is not None else WEB_DOCS

    pipeline = RAGPipeline.__new__(RAGPipeline)
    pipeline.config = RAGConfig(
        enable_crag=enable_crag,
        enable_self_rag=enable_self_rag,
        enable_long_context=enable_long_context,
        enable_evaluation=False,
        enable_raptor=False,
        enable_multi_query=True,
        final_top_k=5,
        rerank_top_k=10,
        max_retrieval_retries=max_retries,
        relevance_weight=0.7,
        freshness_weight=0.3,
        long_context_min_chars=100,
    )
    pipeline.router = FakeRouter(route)
    pipeline.query_processor = FakeQueryProcessor(extra_queries)
    pipeline.chroma = ChromaRetriever(
        retriever=SimpleNamespace(invoke=lambda q: list(local_docs))
    )
    pipeline.web = SimpleNamespace(retrieve=lambda q: list(web_docs))
    pipeline.raptor = SimpleNamespace(is_ready=lambda: False)
    pipeline.hybrid = HybridRetriever(
        local=pipeline.chroma,
        web=pipeline.web,
        use_raptor=False,
    )
    pipeline.reranker = FakeReranker()
    pipeline.generation_chain = FakeGeneration()
    pipeline.conversation_memory = FakeMemory()
    pipeline.evaluator = None
    pipeline.long_context = None
    pipeline.crag = None
    pipeline.self_rag = FakeSupportChecker()
    pipeline.llm = None
    pipeline.vectorstore = None

    return pipeline


# Phase 3 — LOCAL retrieval


class TestLocalRetrieval:
    def test_local_route_returns_local_docs(self):
        pipeline = _build_pipeline(route=LOCAL, web_docs=[])
        result = pipeline.run("What is RAPTOR?", evaluate=False, route="LOCAL")

        assert result["route"] == LOCAL
        assert len(result["retrieved_documents"]) > 0
        assert result["answer"] != ""

    def test_local_deduplication(self):
        duped = SAMPLE_DOCS + [SAMPLE_DOCS[0]]  # duplicate
        pipeline = _build_pipeline(route=LOCAL, local_docs=duped, web_docs=[])
        result = pipeline.run("What is RAPTOR?", evaluate=False, route="LOCAL")

        assert len(result["retrieved_documents"]) < len(duped)

    def test_local_empty_index(self):
        pipeline = _build_pipeline(route=LOCAL, local_docs=[], web_docs=[])
        pipeline.chroma = ChromaRetriever(retriever=None)
        pipeline.hybrid = HybridRetriever(
            local=pipeline.chroma, web=pipeline.web, use_raptor=False
        )
        result = pipeline.run("What is RAPTOR?", evaluate=False, route="LOCAL")

        assert result["answer"] != ""
        assert len(result["retrieved_documents"]) == 0


# Phase 4 — WEB retrieval

class TestWebRetrieval:
    def test_provider_failures_are_preserved_for_web_fallback_results(self):
        pipeline = _build_pipeline(route=WEB, local_docs=[], web_docs=[])
        errors = [
            {"provider": "Tavily", "type": "ConnectionError", "status": None},
            {"provider": "Wikipedia", "type": "ConnectionError", "status": None},
        ]
        pipeline.web.last_errors = errors

        result = pipeline.run("recent retrieval news", evaluate=False, route=WEB)

        assert result["route"] == WEB
        assert result["provider_errors"] == errors
        assert result["retrieved_documents"] == []
        assert result["answer"] == (
            "The information is not available in the retrieved evidence."
        )

    def test_web_fallback_returns_a_complete_pipeline_result(self):
        pipeline = _build_pipeline(
            route=WEB,
            local_docs=[],
            web_docs=WEB_DOCS,
        )

        result = pipeline.run(
            "What are the latest developments in retrieval augmented generation?",
            evaluate=False,
            route=WEB,
        )

        assert result["route"] == WEB
        assert result["provider_errors"] == []
        assert result["retrieved_documents"]
        assert result["answer"]

    def test_web_route_returns_web_docs(self):
        pipeline = _build_pipeline(route=WEB)
        result = pipeline.run("latest quantum computing", evaluate=False, route="WEB")

        assert result["route"] == WEB
        assert len(result["retrieved_documents"]) > 0
        sources = {doc.metadata.get("source") for doc in result["retrieved_documents"]}
        assert sources & {"web_search", "wikipedia"}

    def test_web_no_results(self):
        pipeline = _build_pipeline(route=WEB, web_docs=[])
        pipeline.web = SimpleNamespace(retrieve=lambda q: [])
        pipeline.hybrid = HybridRetriever(
            local=pipeline.chroma, web=pipeline.web, use_raptor=False
        )
        result = pipeline.run("anything", evaluate=False, route="WEB")

        assert len(result["retrieved_documents"]) == 0
        assert result["answer"] != ""


# Phase 5 — HYBRID retrieval

class TestHybridRetrieval:
    def test_retrieval_boundaries_assign_explicit_source_types(self):
        local_doc = Document(page_content="private index content", metadata={})
        web_doc = Document(page_content="public page content", metadata={"source": "web_search"})
        hybrid = HybridRetriever(
            local=ChromaRetriever(retriever=SimpleNamespace(invoke=lambda _query: [local_doc])),
            web=SimpleNamespace(retrieve=lambda _query: [web_doc]),
            use_raptor=False,
        )

        assert hybrid.retrieve_local("query")[0].metadata["source_type"] == "local"
        assert hybrid.retrieve_web("query")[0].metadata["source_type"] == "web"

    def test_unknown_source_stays_unknown_in_context_and_is_not_local_evidence(self):
        from src.pipeline.generation_rag import format_evidence_docs

        unknown = Document(page_content="unclassified content", metadata={})
        assert classify_source(unknown.metadata) == "unknown"
        assert '"source_type": "unknown"' in format_evidence_docs([unknown])
        url_only = Document(
            page_content="unclassified page",
            metadata={"source": "https://example.test/manual.pdf"},
        )
        assert classify_source(url_only.metadata) == "unknown"

        web = Document(
            page_content="web result",
            metadata={"source": "web_search", "source_type": "web"},
        )
        evidence = select_hybrid_evidence([unknown, web], top_k=1)
        assert evidence == [unknown]
        assert all(classify_source(doc.metadata) != "local" for doc in evidence)

    def test_unknown_candidate_does_not_displace_a_relevant_local_candidate(self):
        unknown = Document(page_content="uncertain provenance", metadata={})
        web_docs = [
            Document(page_content=f"web {i}", metadata={"source": "web_search"})
            for i in range(5)
        ]
        local = Document(
            page_content="local evidence",
            metadata={"source_type": "local", "source": "sample.txt"},
        )

        selected = select_hybrid_evidence(web_docs + [unknown, local], top_k=5)

        assert local in selected
        assert len(selected) == 5

    def test_hybrid_combines_sources(self):
        pipeline = _build_pipeline(route=HYBRID)
        result = pipeline.run("RAG vs fine-tuning", evaluate=False, route="HYBRID")

        assert result["route"] == HYBRID
        sources = {doc.metadata.get("source") for doc in result["retrieved_documents"]}
        has_local = any(s not in ("web_search", "wikipedia") for s in sources)
        has_web = any(s in ("web_search", "wikipedia") for s in sources)
        assert has_local, "Hybrid should include local documents"
        assert has_web, "Hybrid should include web documents"

    @staticmethod
    def _rank_web_before_local(pipeline):
        class WebFirstReranker:
            def rerank(self, query, documents, top_k=None):
                ordered = sorted(
                    documents,
                    key=lambda doc: doc.metadata.get("source") != "web_search",
                )
                scored = [(doc, float(len(ordered) - i)) for i, doc in enumerate(ordered)]
                return scored[:top_k] if top_k is not None else scored

        pipeline.reranker = WebFirstReranker()

    @staticmethod
    def _marker_and_web_docs():
        local = Document(
            page_content=(
                "Local RAG ingestion verification marker: quasar-7319. "
                "This sample document is stored in ChromaDB."
            ),
            metadata={"source": "sample_rag.txt"},
        )
        web = [
            Document(
                page_content=f"Recent retrieval augmented generation update {i}.",
                metadata={"source": "web_search", "title": f"Web result {i}", "url": f"https://example.test/{i}"},
            )
            for i in range(5)
        ]
        return local, web

    def test_hybrid_grades_full_pool_and_keeps_relevant_local_marker(self):
        local, web = self._marker_and_web_docs()
        pipeline = _build_pipeline(route=HYBRID, local_docs=[local], web_docs=web)
        self._rank_web_before_local(pipeline)
        graded_pools = []

        def approve_all(query, documents):
            graded_pools.append(list(documents))
            return EvidenceEvaluation(
                sufficient=True,
                requires_more_retrieval=False,
                relevant_documents=list(documents),
                reason="Approved by deterministic test grader.",
            )

        pipeline.evaluate_evidence = approve_all
        result = pipeline.run(
            "Using the local document and current external information, explain "
            "quasar-7319 and summarize recent RAG developments.",
            evaluate=False,
            route="HYBRID",
        )

        assert len(graded_pools[0]) == 6
        assert sum(doc.metadata.get("source") == "web_search" for doc in result["evidence"]) == 4
        assert any("quasar-7319" in doc.page_content for doc in result["evidence"])
        assert "quasar-7319" in result["context"]
        assert any("Recent retrieval augmented generation update" in doc.page_content
                   for doc in result["evidence"])

    def test_hybrid_excludes_local_candidate_rejected_by_grader(self):
        local, web = self._marker_and_web_docs()
        pipeline = _build_pipeline(route=HYBRID, local_docs=[local], web_docs=web)
        self._rank_web_before_local(pipeline)

        def reject_local(query, documents):
            approved = [doc for doc in documents if doc is not local]
            return EvidenceEvaluation(
                sufficient=bool(approved),
                requires_more_retrieval=not bool(approved),
                relevant_documents=approved,
                reason="Marker document rejected as irrelevant for this test.",
            )

        pipeline.evaluate_evidence = reject_local
        result = pipeline.run("Recent RAG developments", evaluate=False, route="HYBRID")

        assert len(result["evidence"]) == 5
        assert all(doc.metadata.get("source") == "web_search" for doc in result["evidence"])
        assert "quasar-7319" not in result["context"]

    def test_hybrid_without_approved_local_uses_top_web_candidates(self):
        web = [
            Document(
                page_content=f"Web RAG evidence {i}",
                metadata={"source": "web_search", "url": f"https://example.test/{i}"},
            )
            for i in range(6)
        ]
        pipeline = _build_pipeline(route=HYBRID, local_docs=[], web_docs=web)
        pipeline.evaluate_evidence = lambda query, documents: EvidenceEvaluation(
            sufficient=True,
            requires_more_retrieval=False,
            relevant_documents=list(documents),
            reason="Web evidence approved.",
        )

        result = pipeline.run("Recent RAG developments", evaluate=False, route="HYBRID")

        assert len(result["evidence"]) == 5
        assert all(doc.metadata.get("source") == "web_search" for doc in result["evidence"])
        assert result["evidence"] == result["reranked_documents"][:5]

    @pytest.mark.parametrize("route", [LOCAL, WEB])
    def test_non_hybrid_still_grades_only_final_top_k(self, route):
        docs = [
            Document(page_content=f"candidate {i}", metadata={"source": "web_search" if route == WEB else "local"})
            for i in range(6)
        ]
        pipeline = _build_pipeline(
            route=route,
            local_docs=docs if route == LOCAL else [],
            web_docs=docs if route == WEB else [],
        )
        graded_counts = []
        pipeline.evaluate_evidence = lambda query, documents: (
            graded_counts.append(len(documents))
            or EvidenceEvaluation(
                sufficient=True,
                requires_more_retrieval=False,
                relevant_documents=list(documents),
                reason="Approved.",
            )
        )

        result = pipeline.run("candidate question", evaluate=False, route=route)

        assert graded_counts == [5]
        assert len(result["evidence"]) == 5


# Phase 6 — Multi-Query

class TestMultiQuery:
    def test_original_query_preserved(self):
        processor = QueryProcessor(enable_multi_query=True, max_variations=4)
        processor.generator = MagicMock(
            return_value=["variation one", "variation two", "variation three"]
        )
        queries = processor.process("original question")

        assert queries[0] == "original question"
        assert "variation one" in queries

    def test_duplicates_removed(self):
        processor = QueryProcessor(enable_multi_query=True, max_variations=5)
        processor.generator = MagicMock(
            return_value=["Original Question", "new query", "another one"]
        )
        queries = processor.process("original question")

        lower_queries = [q.lower() for q in queries]
        assert len(lower_queries) == len(set(lower_queries))

    def test_empty_queries_removed(self):
        processor = QueryProcessor(enable_multi_query=True, max_variations=5)
        processor.generator = MagicMock(return_value=["", "  ", "valid query", ""])
        queries = processor.process("original")

        assert all(q.strip() for q in queries)

    def test_query_generator_preamble_is_not_retrieved(self):
        processor = QueryProcessor(enable_multi_query=True, max_variations=5)
        processor.generator = SimpleNamespace(invoke=lambda payload: (
            "Here are five alternative versions of the original question:\n"
            "How does RAPTOR organize retrieved evidence?\n"
            "What structure does RAPTOR use for evidence?"
        ))
        queries = processor.process("How does RAPTOR organize retrieved evidence?")
        assert queries == [
            "How does RAPTOR organize retrieved evidence?",
            "What structure does RAPTOR use for evidence?",
        ]

    def test_max_variations_respected(self):
        processor = QueryProcessor(enable_multi_query=True, max_variations=2)
        processor.generator = MagicMock(
            return_value=["q1", "q2", "q3", "q4", "q5"]
        )
        queries = processor.process("original")
        assert len(queries) <= 2

    def test_generator_failure_returns_original(self):
        processor = QueryProcessor(enable_multi_query=True, max_variations=5)
        processor.generator = MagicMock(side_effect=RuntimeError("LLM down"))
        queries = processor.process("my question")

        assert queries == ["my question"]

    def test_disabled_multi_query(self):
        processor = QueryProcessor(enable_multi_query=False)
        queries = processor.process("test")
        assert queries == ["test"]

    def test_retrieval_uses_all_queries(self):
        pipeline = _build_pipeline(
            route=LOCAL,
            extra_queries=["alt query 1", "alt query 2"],
            web_docs=[],
        )
        result = pipeline.run("original", evaluate=False, route="LOCAL")

        assert len(result["queries"]) == 3
        # Retrieval should have produced docs from all queries
        assert len(result["retrieved_documents"]) > 0


# Phase 7 — Reranking + Freshness

class TestRerankingFreshness:
    def test_freshness_with_valid_date(self):
        doc = Document(page_content="x", metadata={"date": datetime.now().strftime("%Y-%m-%d")})
        assert extract_document_datetime(doc) is not None
        assert freshness_score(doc) > 0.0

    def test_freshness_without_date(self):
        doc = Document(page_content="x", metadata={})
        assert extract_document_datetime(doc) is None
        assert freshness_score(doc) == 0.0

    def test_freshness_with_malformed_date(self):
        doc = Document(page_content="x", metadata={"date": {"year": 2020}})
        assert extract_document_datetime(doc) is None
        assert freshness_score(doc) == 0.0

    def test_freshness_with_none_date(self):
        doc = Document(page_content="x", metadata={"date": None})
        assert freshness_score(doc) == 0.0

    def test_apply_freshness_ranking_ordering(self):
        recent = Document(
            page_content="recent",
            metadata={"date": datetime.now().strftime("%Y-%m-%d")},
        )
        old = Document(
            page_content="old",
            metadata={"date": (datetime.now() - timedelta(days=3650)).strftime("%Y-%m-%d")},
        )
        ranked = apply_freshness_ranking(
            [old, recent],
            relevance_scores=[0.5, 0.5],
            relevance_weight=0.5,
            freshness_weight=0.5,
        )
        assert ranked[0] is recent

    def test_freshness_does_not_crash_on_mixed_dates(self):
        docs = [
            Document(page_content="a", metadata={"date": "2024-01-01"}),
            Document(page_content="b", metadata={}),
            Document(page_content="c", metadata={"date": "not-a-date"}),
            Document(page_content="d", metadata={"published_date": None}),
        ]
        # Should not raise
        ranked = apply_freshness_ranking(docs, relevance_scores=[1.0, 0.5, 0.3, 0.1])
        assert len(ranked) == 4

    def test_rerank_with_freshness_separate_stages(self):
        """Verify freshness is a separate stage from CrossEncoder reranking."""
        docs = [
            Document(page_content="RAPTOR", metadata={"date": "2024-08-01"}),
            Document(page_content="unrelated", metadata={}),
        ]
        reranker = FakeReranker()
        ranked = rerank_with_freshness(
            query="RAPTOR",
            documents=docs,
            reranker=reranker,
            relevance_weight=0.7,
            freshness_weight=0.3,
        )
        assert len(ranked) == 2

    def test_freshness_not_passed_to_rerank_documents(self):
        """Confirm that freshness_aware is NOT passed to rerank_documents."""
        reranker = CrossEncoderReranker(top_k=5)
        import inspect
        sig = inspect.signature(reranker.rerank_documents)
        param_names = set(sig.parameters.keys())
        assert "freshness_aware" not in param_names


# Phase 8 — CRAG

class TestCRAG:
    def test_crag_sufficient_evidence(self):
        from src.advanced_RAG.CRAG.crag import CRAGEvaluator

        class FakeGrader:
            def invoke(self, payload):
                return "YES"

        evaluator = CRAGEvaluator.__new__(CRAGEvaluator)
        evaluator.min_relevant = 1
        evaluator.retrieval_grader = FakeGrader()

        docs = [Document(page_content="RAPTOR uses tree-based retrieval.")]
        result = evaluator.evaluate("What is RAPTOR?", docs)

        assert result.sufficient is True
        assert result.requires_more_retrieval is False
        assert len(result.relevant_documents) == 1

    def test_crag_insufficient_evidence(self):
        from src.advanced_RAG.CRAG.crag import CRAGEvaluator

        class FakeGrader:
            def invoke(self, payload):
                return "NO"

        evaluator = CRAGEvaluator.__new__(CRAGEvaluator)
        evaluator.min_relevant = 1
        evaluator.retrieval_grader = FakeGrader()

        docs = [Document(page_content="Weather forecast")]
        result = evaluator.evaluate("What is RAPTOR?", docs)

        assert result.sufficient is False
        assert result.requires_more_retrieval is True
        assert len(result.relevant_documents) == 0

    def test_crag_empty_documents(self):
        from src.advanced_RAG.CRAG.crag import CRAGEvaluator

        evaluator = CRAGEvaluator.__new__(CRAGEvaluator)
        evaluator.min_relevant = 1
        result = evaluator.evaluate("What is RAPTOR?", [])

        assert result.sufficient is False
        assert result.requires_more_retrieval is True

    def test_crag_triggers_retry_in_pipeline(self):
        """When CRAG says insufficient, pipeline should retry retrieval."""
        pipeline = _build_pipeline(
            route=LOCAL, enable_crag=True, max_retries=1, web_docs=[]
        )

        class AlwaysInsufficientCRAG:
            min_relevant = 1
            def evaluate(self, query, documents):
                return EvidenceEvaluation(
                    sufficient=False,
                    requires_more_retrieval=True,
                    relevant_documents=[],
                    reason="Insufficient evidence",
                )

        pipeline.crag = AlwaysInsufficientCRAG()
        pipeline.config = RAGConfig(
            enable_crag=True, enable_self_rag=False, enable_long_context=False,
            enable_evaluation=False, enable_raptor=False, enable_multi_query=False,
            max_retrieval_retries=1, final_top_k=5, rerank_top_k=10,
            relevance_weight=0.7, freshness_weight=0.3,
        )
        result = pipeline.run("What is RAPTOR?", evaluate=False, route="LOCAL")

        # Pipeline should still produce an answer even after retries
        assert result["answer"] != ""


# Phase 9 — Self-RAG

class TestSelfRAG:
    def test_self_rag_sufficient_evidence(self):
        from src.advanced_RAG.Self_RAG.self_rag import SelfRAG

        class FakeGrader:
            def invoke(self, payload):
                return "YES"

        self_rag = SelfRAG.__new__(SelfRAG)
        self_rag.relevance_chain = FakeGrader()

        docs = [Document(page_content="RAPTOR uses tree-based retrieval.")]
        result = self_rag.evaluate_evidence("What is RAPTOR?", docs)

        assert result.sufficient is True
        assert len(result.relevant_documents) == 1

    def test_self_rag_insufficient_evidence(self):
        from src.advanced_RAG.Self_RAG.self_rag import SelfRAG

        class FakeGrader:
            def invoke(self, payload):
                return "NO"

        self_rag = SelfRAG.__new__(SelfRAG)
        self_rag.relevance_chain = FakeGrader()

        docs = [Document(page_content="Weather forecast")]
        result = self_rag.evaluate_evidence("What is RAPTOR?", docs)

        assert result.sufficient is False
        assert result.requires_more_retrieval is True

    def test_self_rag_empty_documents(self):
        from src.advanced_RAG.Self_RAG.self_rag import SelfRAG

        self_rag = SelfRAG.__new__(SelfRAG)
        result = self_rag.evaluate_evidence("What is RAPTOR?", [])

        assert result.requires_more_retrieval is True

    def test_self_rag_in_pipeline(self):
        """When Self-RAG finds insufficient evidence, pipeline handles it."""
        pipeline = _build_pipeline(
            route=LOCAL, enable_self_rag=True, max_retries=1, web_docs=[]
        )

        class AlwaysInsufficientSelfRAG:
            def evaluate_evidence(self, query, documents):
                return EvidenceEvaluation(
                    sufficient=False,
                    requires_more_retrieval=True,
                    relevant_documents=[],
                    reason="Self-RAG found no relevant documents.",
                )

        # Mock the pipeline to use our fake Self-RAG
        pipeline.config = RAGConfig(
            enable_crag=False, enable_self_rag=True, enable_long_context=False,
            enable_evaluation=False, enable_raptor=False, enable_multi_query=False,
            max_retrieval_retries=1, final_top_k=5, rerank_top_k=10,
            relevance_weight=0.7, freshness_weight=0.3,
        )
        pipeline.self_rag = AlwaysInsufficientSelfRAG()
        pipeline.chroma = ChromaRetriever(
            retriever=SimpleNamespace(invoke=lambda q: list(SAMPLE_DOCS))
        )
        # Override evaluate_evidence to use our mock
        original_evaluate = pipeline.evaluate_evidence

        def patched_evaluate(query, documents):
            # Simulate the pipeline's evaluate_evidence with our Self-RAG
            eval_result = EvidenceEvaluation(
                sufficient=True, requires_more_retrieval=False,
                relevant_documents=documents, reason="Accepted.",
            )
            try:
                self_eval = AlwaysInsufficientSelfRAG().evaluate_evidence(query, documents)
                if self_eval.requires_more_retrieval:
                    eval_result = EvidenceEvaluation(
                        sufficient=False, requires_more_retrieval=True,
                        relevant_documents=[], reason=self_eval.reason,
                    )
            except Exception:
                pass
            return eval_result

        pipeline.evaluate_evidence = patched_evaluate
        result = pipeline.run("What is RAPTOR?", evaluate=False, route="LOCAL")

        assert result["answer"] != ""


# Phase 10 — Long Context

class TestLongContext:
    def test_compression_rejects_new_identifier_tokens(self):
        pipeline = RAGPipeline.__new__(RAGPipeline)
        pipeline.config = RAGConfig(
            enable_long_context=True,
            long_context_min_chars=1,
        )
        pipeline.long_context = SimpleNamespace(
            compress_context=lambda context, query: (
                f"{context}\nUnsupported marker: quasar-7319"
            )
        )
        evidence = [
            Document(
                page_content="The source discusses retrieval augmented generation.",
                metadata={"source": "local"},
            )
        ]

        context, used_long_context = pipeline.build_context(
            "Explain retrieval augmented generation.",
            evidence,
        )

        from src.pipeline.generation_rag import format_evidence_docs

        assert context == format_evidence_docs(evidence)
        assert "quasar-7319" not in context
        assert used_long_context is False

    def test_long_context_not_used_when_short(self):
        pipeline = _build_pipeline(route=LOCAL, enable_long_context=True, web_docs=[])
        pipeline.config = RAGConfig(
            enable_crag=False, enable_self_rag=False, enable_long_context=True,
            enable_evaluation=False, enable_raptor=False, enable_multi_query=False,
            max_retrieval_retries=0, final_top_k=5, rerank_top_k=10,
            relevance_weight=0.7, freshness_weight=0.3,
            long_context_min_chars=999999,  # Very high threshold
        )
        pipeline.long_context = SimpleNamespace(
            compress_context=lambda context, query: "compressed"
        )
        result = pipeline.run("What is RAPTOR?", evaluate=False, route="LOCAL")

        assert result["long_context_used"] is False

    def test_long_context_used_when_large(self):
        big_docs = [
            Document(page_content="x " * 3000, metadata={"url": f"http://{i}"})
            for i in range(3)
        ]
        pipeline = _build_pipeline(route=LOCAL, local_docs=big_docs, web_docs=[])
        pipeline.config = RAGConfig(
            enable_crag=False, enable_self_rag=False, enable_long_context=True,
            enable_evaluation=False, enable_raptor=False, enable_multi_query=False,
            max_retrieval_retries=0, final_top_k=5, rerank_top_k=10,
            relevance_weight=0.7, freshness_weight=0.3,
            long_context_min_chars=100,
        )
        pipeline.long_context = SimpleNamespace(
            compress_context=lambda context, query: context
        )
        result = pipeline.run("test", evaluate=False, route="LOCAL")

        assert result["long_context_used"] is True

    def test_hybrid_context_uses_final_evidence_and_rejects_injected_marker(self):
        web_docs = [
            Document(
                page_content=f"Selected web evidence {i}.",
                metadata={"source": "web_search", "url": f"https://example.test/{i}"},
            )
            for i in range(5)
        ]
        pipeline = _build_pipeline(route=HYBRID, local_docs=[], web_docs=web_docs)
        pipeline.config.enable_long_context = True
        pipeline.config.long_context_min_chars = 1
        compression_inputs = []

        def inject_marker(context, query):
            compression_inputs.append(context)
            return f"{context}\nUnsupported marker from query: quasar-7319"

        pipeline.long_context = SimpleNamespace(compress_context=inject_marker)
        pipeline.evaluate_evidence = lambda query, documents: EvidenceEvaluation(
            sufficient=True,
            requires_more_retrieval=False,
            relevant_documents=list(documents),
            reason="Web evidence approved.",
        )

        result = pipeline.run(
            "What does quasar-7319 identify in the local source?",
            evaluate=False,
            route="HYBRID",
        )

        from src.pipeline.generation_rag import format_evidence_docs

        expected_context = format_evidence_docs(result["evidence"])
        assert compression_inputs == [expected_context]
        assert result["context"] == expected_context
        assert "quasar-7319" not in result["context"]
        assert result["long_context_used"] is False


# Phase 12 — Failure Handling

class TestFailureHandling:
    def test_empty_query_raises(self):
        pipeline = _build_pipeline()
        with pytest.raises(ValueError, match="empty"):
            pipeline.run("", evaluate=False)

    def test_whitespace_query_raises(self):
        pipeline = _build_pipeline()
        with pytest.raises(ValueError, match="empty"):
            pipeline.run("   ", evaluate=False)

    def test_no_retrieved_documents(self):
        pipeline = _build_pipeline(route=LOCAL, local_docs=[], web_docs=[])
        pipeline.chroma = ChromaRetriever(retriever=None)
        pipeline.hybrid = HybridRetriever(
            local=pipeline.chroma, web=pipeline.web, use_raptor=False
        )
        result = pipeline.run("anything", evaluate=False, route="LOCAL")

        assert "not available" in result["answer"].lower() or result["answer"] != ""

    def test_invalid_router_output_defaults_to_hybrid(self):
        assert parse_route("GARBAGE") == HYBRID
        assert parse_route(None) == HYBRID
        assert parse_route("") == HYBRID

    def test_missing_document_metadata(self):
        doc = Document(page_content="test", metadata={})
        assert freshness_score(doc) == 0.0

    def test_none_date_metadata(self):
        doc = Document(page_content="test", metadata={"date": None})
        assert freshness_score(doc) == 0.0

    def test_malformed_date_metadata(self):
        doc = Document(page_content="test", metadata={"date": {"nested": True}})
        assert freshness_score(doc) == 0.0

    def test_empty_generation_output_returns_fallback(self):
        pipeline = _build_pipeline(route=LOCAL, web_docs=[])
        pipeline.generation_chain = SimpleNamespace(
            invoke=lambda payload: ""
        )
        # Empty context should trigger the "not available" path
        pipeline.chroma = ChromaRetriever(retriever=None)
        pipeline.hybrid = HybridRetriever(
            local=pipeline.chroma, web=pipeline.web, use_raptor=False
        )
        result = pipeline.run("test", evaluate=False, route="LOCAL")
        assert result["answer"] != ""

    def test_deduplication_empty_list(self):
        assert remove_duplicates([]) == []

    def test_select_evidence_empty(self):
        assert select_evidence([], top_k=5) == []

    def test_query_processor_empty_llm_output(self):
        proc = QueryProcessor(enable_multi_query=True, max_variations=3)
        proc.generator = SimpleNamespace(invoke=lambda payload: "")
        result = proc.process("test query")
        assert result == ["test query"]


# Complete pipeline flow tests

class TestCompletePipelineFlow:
    @pytest.mark.parametrize(
        "query",
        ["hello", "Hello, how are you doing ?", "hey there!", "How's it going?"],
    )
    def test_standalone_greetings_go_directly_to_ollama(self, query):
        pipeline = _build_pipeline(route=WEB)
        pipeline.personal_website_url = ""
        calls = []
        pipeline.conversation_memory = SimpleNamespace(
            chat=lambda user_message, llm: calls.append((user_message, llm))
            or "Hello! I'm doing well."
        )
        pipeline.retrieve = lambda *args, **kwargs: pytest.fail(
            "greetings must not enter retrieval"
        )

        result = pipeline.run(query, evaluate=False)

        assert result["route"] == "OLLAMA"
        assert result["mode"] == "direct_ollama"
        assert result["answer"] == "Hello! I'm doing well."
        assert result["retrieved_documents"] == []
        assert calls == [(query.strip(), pipeline.llm)]

    @pytest.mark.parametrize(
        "query",
        [
            "Hello, what is the latest RAG news?",
            "Hi, who is the current president of France?",
            "Hello, explain ChromaDB.",
        ],
    )
    def test_greeting_prefix_does_not_bypass_retrieval_for_information(self, query):
        assert RAGPipeline.is_smalltalk_query(query) is False

    def test_full_local_pipeline(self):
        pipeline = _build_pipeline(route=LOCAL, web_docs=[])
        result = pipeline.run("What is RAPTOR?", evaluate=False, route="LOCAL")

        # Verify all expected keys present
        assert "query" in result
        assert "route" in result
        assert "queries" in result
        assert "answer" in result
        assert "context" in result
        assert "retrieved_documents" in result
        assert "reranked_documents" in result
        assert "evidence" in result
        assert "evidence_evaluation" in result
        assert "long_context_used" in result

        # Verify flow
        assert result["route"] == LOCAL
        assert result["queries"][0] == "What is RAPTOR?"
        assert result["answer"] != ""
        assert isinstance(result["evidence_evaluation"], dict)

    def test_full_web_pipeline(self):
        pipeline = _build_pipeline(route=WEB)
        result = pipeline.run("quantum computing", evaluate=False, route="WEB")

        assert result["route"] == WEB
        assert len(result["retrieved_documents"]) > 0
        assert result["answer"] != ""

    def test_full_hybrid_pipeline(self):
        pipeline = _build_pipeline(route=HYBRID)
        result = pipeline.run("RAG vs fine-tuning", evaluate=False, route="HYBRID")

        assert result["route"] == HYBRID
        assert len(result["retrieved_documents"]) > 0
        assert result["answer"] != ""

    def test_pipeline_stores_memory(self):
        memory_calls = []

        class TrackingMemory:
            def add_message(self, msg):
                memory_calls.append(msg)

        pipeline = _build_pipeline(route=LOCAL, web_docs=[])
        pipeline.conversation_memory = TrackingMemory()
        pipeline.run("test", evaluate=False, route="LOCAL")

        assert len(memory_calls) == 2  # HumanMessage + AIMessage

    def test_retry_retrieval_on_insufficient_evidence(self):
        """Verify the retry loop actually executes."""
        call_count = {"retrieve": 0}
        original_docs = list(SAMPLE_DOCS)

        pipeline = _build_pipeline(
            route=LOCAL, web_docs=WEB_DOCS, max_retries=1
        )

        original_retrieve = pipeline.retrieve

        def counting_retrieve(queries, route):
            call_count["retrieve"] += 1
            return original_retrieve(queries, route)

        pipeline.retrieve = counting_retrieve

        # First evaluation returns insufficient, second returns sufficient
        eval_count = {"count": 0}

        def alternating_evaluate(query, documents):
            eval_count["count"] += 1
            if eval_count["count"] == 1:
                return EvidenceEvaluation(
                    sufficient=False,
                    requires_more_retrieval=True,
                    relevant_documents=[],
                    reason="First try insufficient.",
                )
            return EvidenceEvaluation(
                sufficient=True,
                requires_more_retrieval=False,
                relevant_documents=documents,
                reason="Second try sufficient.",
            )

        pipeline.evaluate_evidence = alternating_evaluate

        result = pipeline.run("What is RAPTOR?", evaluate=False, route="LOCAL")

        # Should have called retrieve at least twice (initial + retry)
        assert call_count["retrieve"] >= 2
        assert result["answer"] != ""

    def test_route_override(self):
        """Explicit route= parameter should override the router."""
        pipeline = _build_pipeline(route=LOCAL)  # Router says LOCAL
        result = pipeline.run("test", evaluate=False, route="WEB")
        assert result["route"] == WEB

    def test_decision_field_matches_route(self):
        pipeline = _build_pipeline(route=HYBRID)
        result = pipeline.run("test", evaluate=False, route="HYBRID")
        assert result["route"] == HYBRID
        assert result["decision"] == "NOT_ANSWERABLE"
        assert result["mode"] == "hybrid_rag"

    def test_router_selects_actual_retrieval_route(self):
        pipeline = _build_pipeline(route=WEB)
        calls = []
        original = pipeline.retrieve

        def recording_retrieve(queries, route):
            calls.append(route)
            return original(queries, route)

        pipeline.retrieve = recording_retrieve
        result = pipeline.run("a stable question", evaluate=False)
        assert calls[0] == WEB
        assert result["route"] == WEB

    def test_insufficient_evidence_blocks_generation(self):
        pipeline = _build_pipeline(route=LOCAL, max_retries=0)
        pipeline.evaluate_evidence = lambda query, docs: EvidenceEvaluation(
            sufficient=False, requires_more_retrieval=True,
            relevant_documents=[], reason="irrelevant",
        )
        generated = []
        pipeline.generation_chain = SimpleNamespace(
            invoke=lambda payload: generated.append(payload) or "should not happen"
        )
        result = pipeline.run("unsupported question", evaluate=False, route="LOCAL")
        assert not generated
        assert result["answer"].startswith("NOT_ANSWERABLE")


class TestPostGenerationSupportGate:
    def _pipeline(self, verdicts, generated=None, route=LOCAL):
        pipeline = _build_pipeline(route=route, web_docs=WEB_DOCS)
        pipeline.self_rag = FakeSupportChecker(verdicts)
        generated = list(generated or ["supported answer"])
        calls = []

        def generate(query, context, constrained=False):
            calls.append((query, context, constrained))
            return generated.pop(0)

        pipeline.generate = generate
        return pipeline, calls

    def test_supported_answer_returns_unchanged(self):
        pipeline, calls = self._pipeline(["YES"], ["exactly supported"])

        result = pipeline.run("question", evaluate=False, route="LOCAL")

        assert result["answer"] == "exactly supported"
        assert len(calls) == 1
        assert pipeline.self_rag.calls[0][0] == "exactly supported"

    def test_no_triggers_exactly_one_constrained_regeneration(self):
        pipeline, calls = self._pipeline(
            ["NO", "YES"], ["unsupported draft", "supported rewrite"]
        )

        result = pipeline.run("question", evaluate=False, route="LOCAL")

        assert len(calls) == 2
        assert calls[1][2] is True
        assert result["answer"] == "supported rewrite"
        assert len(pipeline.self_rag.calls) == 2

    def test_unsupported_regenerated_answer_is_rejected(self):
        pipeline, calls = self._pipeline(
            ["NO", "NO"], ["unsupported draft", "still unsupported"]
        )

        result = pipeline.run("question", evaluate=False, route="LOCAL")

        assert len(calls) == 2
        assert result["answer"].startswith("NOT_ANSWERABLE:")
        assert "unsupported" not in result["answer"]

    @pytest.mark.parametrize("verdict", ["UNKNOWN", "YES, but not sure", "malformed"])
    def test_unclear_verdict_fails_closed_without_regeneration(self, verdict):
        pipeline, calls = self._pipeline([verdict], ["must not escape"])

        result = pipeline.run("question", evaluate=False, route="LOCAL")

        assert len(calls) == 1
        assert result["answer"].startswith("NOT_ANSWERABLE:")
        assert "must not escape" not in result["answer"]

    def test_checker_exception_fails_closed_without_regeneration(self):
        pipeline, calls = self._pipeline(
            [RuntimeError("checker unavailable")], ["must not escape"]
        )

        result = pipeline.run("question", evaluate=False, route="LOCAL")

        assert len(calls) == 1
        assert result["answer"].startswith("NOT_ANSWERABLE:")
        assert "must not escape" not in result["answer"]

    def test_checker_receives_exact_generation_context(self):
        pipeline, calls = self._pipeline(["YES"], ["supported answer"])
        exact_context = "compressed context passed to the LLM"
        pipeline.build_context = lambda query, evidence: (exact_context, True)

        result = pipeline.run("question", evaluate=False, route="LOCAL")

        assert calls[0][1] == exact_context
        assert pipeline.self_rag.calls[0][1] == exact_context
        assert result["context"] == exact_context

    def test_hybrid_rejects_web_fact_attributed_to_local_marker(self):
        from src.advanced_RAG.Self_RAG.self_rag import SelfRAG

        local_text = (
            "Local RAG ingestion verification marker: quasar-7319.\n"
            "This sample document is stored in ChromaDB and can be retrieved "
            "by searching for quasar-7319."
        )
        local_doc = Document(
            page_content=local_text,
            metadata={"source": "sample_rag.txt"},
        )
        web_text = (
            "Creation.com reports a quasar embedded in galaxy NGC 7319, "
            "approximately 8 arcseconds from its center."
        )
        web_doc = Document(
            page_content=web_text,
            metadata={
                "source": "web_search",
                "title": "Quasar embedded in galaxy NGC 7319",
                "url": "https://creation.com/example-ngc-7319",
            },
        )
        question = (
            "What does quasar-7319 identify according to the local document, "
            "and what external information is available about recent RAG?"
        )
        bad_answer = (
            "The local document identifies quasar-7319 as the quasar in "
            "NGC 7319, about 8 arcseconds from its center."
        )
        corrected_answer = (
            "The local document calls quasar-7319 an ingestion verification "
            "marker. Separately, the web article describes a quasar in "
            "NGC 7319 about 8 arcseconds from its center; it does not connect "
            "that object to the local marker."
        )

        pipeline = _build_pipeline(
            route=HYBRID,
            local_docs=[local_doc],
            web_docs=[web_doc],
        )
        pipeline.config.enable_crag = True

        class MockRelevanceGrader:
            def evaluate(self, query, documents):
                # Both texts are topically relevant to the compound query;
                # this intentionally does not decide cross-source attribution.
                return EvidenceEvaluation(
                    sufficient=True,
                    requires_more_retrieval=False,
                    relevant_documents=list(documents),
                    reason="Deterministic topical relevance approval.",
                )

        pipeline.crag = MockRelevanceGrader()

        class FixedReranker:
            def rerank(self, query, documents, top_k=None):
                ordered = [web_doc, local_doc]
                scored = [(doc, float(len(ordered) - i)) for i, doc in enumerate(ordered)]
                return scored[:top_k] if top_k is not None else scored

        pipeline.reranker = FixedReranker()

        class SequenceGenerator:
            def __init__(self):
                self.payloads = []

            def invoke(self, payload):
                self.payloads.append(payload)
                if "Do not attribute facts across evidence source blocks" in payload["question"]:
                    return corrected_answer
                return bad_answer

        generator = SequenceGenerator()
        pipeline.generation_chain = generator

        class SourceAwareChecker:
            def __init__(self):
                self.calls = []

            def check_support_context(self, answer, context, question=None):
                self.calls.append((question, context, answer))
                blocks = context.split("[EVIDENCE END]")
                local_block = next(
                    block for block in blocks
                    if '"source_type": "local"' in block
                )
                web_block = next(
                    block for block in blocks
                    if '"source_type": "web"' in block
                )
                if "identifies quasar-7319 as the quasar" in answer:
                    # The astronomical claim exists only in the web block.
                    assert "NGC 7319" not in local_block
                    assert "8 arcseconds" not in local_block
                    return "NO"
                if (
                    "ingestion verification marker" in local_block
                    and "NGC 7319" in web_block
                    and "8 arcseconds" in web_block
                ):
                    return "YES"
                return "NO"

        checker = SourceAwareChecker()
        pipeline.self_rag = checker

        result = pipeline.run(question, evaluate=False, route="HYBRID")

        assert result["route"] == HYBRID
        assert local_doc in result["evidence"]
        assert web_doc in result["evidence"]
        assert '"source_type": "local"' in result["context"]
        assert '"source_type": "web"' in result["context"]
        assert '"title": "Quasar embedded in galaxy NGC 7319"' in result["context"]
        assert '"url": "https://creation.com/example-ngc-7319"' in result["context"]
        assert checker.calls[0] == (question, result["context"], bad_answer)
        assert checker.calls[1] == (question, result["context"], corrected_answer)
        assert len(generator.payloads) == 2
        assert "Do not attribute facts across evidence source blocks" in generator.payloads[1]["question"]
        assert result["answer"] == corrected_answer
        assert bad_answer not in result["answer"]

    def test_self_rag_support_chain_receives_question_context_and_answer(self):
        from src.advanced_RAG.Self_RAG.self_rag import SelfRAG

        class RecordingChain:
            def __init__(self):
                self.payload = None

            def invoke(self, payload):
                self.payload = payload
                return "NO"

        self_rag = SelfRAG.__new__(SelfRAG)
        self_rag.support_chain = RecordingChain()
        question = "What does quasar-7319 mean locally?"
        context = "Source type: local. Text: ingestion marker."
        answer = "The local marker is an astronomical quasar."

        verdict = self_rag.check_support_context(answer, context, question=question)

        assert verdict == "NO"
        assert self_rag.support_chain.payload == {
            "question": question,
            "context": context,
            "answer": answer,
        }

    def test_constrained_generation_includes_guardrails_and_same_context(self):
        pipeline = _build_pipeline(route=LOCAL, web_docs=[])
        payloads = []
        pipeline.generation_chain = SimpleNamespace(
            invoke=lambda payload: payloads.append(payload) or "rewritten"
        )
        context = "exact compressed context"

        answer = pipeline.generate("What is quasar-7319?", context, constrained=True)

        assert answer == "rewritten"
        assert payloads[0]["context"] == context
        assert "explicitly supported" in payloads[0]["question"]
        assert "identifiers, codes, or marker strings" in payloads[0]["question"]
        assert "Do not attribute facts across evidence source blocks" in payloads[0]["question"]

    @pytest.mark.parametrize("route", [LOCAL, HYBRID])
    def test_local_and_hybrid_routes_keep_existing_result_shape(self, route):
        pipeline, _calls = self._pipeline(["YES"], ["grounded answer"], route=route)

        result = pipeline.run("question", evaluate=False, route=route)

        assert result["route"] == route
        assert result["answer"] == "grounded answer"
        assert isinstance(result["retrieved_documents"], list)
        assert isinstance(result["evidence"], list)
        assert isinstance(result["evidence_evaluation"], dict)
