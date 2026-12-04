from __future__ import annotations

import sys
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

# PROJECT ROOT

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _identifier_tokens(text: str) -> set[str]:
    """Return identifier-like tokens that compression must preserve."""
    tokens = re.findall(r"\b[a-z0-9]+(?:[-_][a-z0-9]+)*\b", text, re.IGNORECASE)
    return {
        token.lower()
        for token in tokens
        if any(character.isdigit() for character in token)
        or "-" in token
        or "_" in token
    }


load_dotenv(PROJECT_ROOT / ".env")


# LANGCHAIN

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from langchain_ollama import ChatOllama, OllamaEmbeddings


# PROJECT IMPORTS

from src.advanced_indexing.raptor import RaptorIndexer

from src.advanced_RAG.CRAG.crag import CRAGEvaluator
from src.advanced_RAG.Long_Context.long_context import LongContext
from src.advanced_RAG.Self_RAG.self_rag import SelfRAG

from src.core.config import RAGConfig

from src.core.models import (
    HYBRID,
    LOCAL,
    WEB,
    VALID_ROUTES,
    EvidenceEvaluation,
)

from src.evaluation.rag_evaluation import RAGEvaluator

from src.memory.memory import ConversationMemory

from src.pipeline.generation_rag import (
    DEFAULT_GENERATION_PROMPT,
    create_answer_chain,
    format_evidence_docs,
)

from src.pipeline.indexing_rag import build_vectorstore

from src.pipeline.retrieval_rag import create_retriever

from src.query_translation.query_processor import QueryProcessor
from src.query_translation.rag_fusion import create_rag_fusion_generator, reciprocal_rank_fusion
from src.query_translation.step_back import create_step_back_generator
from src.query_translation.hyde import create_hyde_generator
from src.query_translation.decomposition import create_sub_question_generator
from src.query_structuring.query_structuring import create_query_analyzer
from src.advanced_indexing.colbert import ColBERTIndexer

from src.Reranking.freshness import rerank_with_freshness
from src.Reranking.reranking import CrossEncoderReranker

from src.retrieval.chroma import ChromaRetriever
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.raptor import RaptorRetriever
from src.retrieval.web import WebRetriever

from src.routing.source_routing import SourceRouter

from src.utils.deduplication import remove_duplicates
from src.utils.evidence import select_evidence


# 
# PERSONAL QUERY GENERATION PROMPT
# (module-level so it isn't rebuilt on every call)
# 

PERSONAL_PROMPT = ChatPromptTemplate.from_template(
    """
You are Arjunx, the personal AI assistant for
Arjun Bhattarai.

Your task is to answer questions about Arjun Bhattarai
and Arjunx using the provided website evidence.

IMPORTANT RULES:

1. Use the website evidence as the primary source.
2. Do not invent information.
3. Do not guess.
4. Do not use unsupported facts about Arjun.
5. If the requested information is not available in the
   website evidence, clearly say so.
6. Answer naturally and concisely.
7. If the user asks who developed, created, built, or made
   Arjunx, identify Arjun Bhattarai as the developer ONLY
   when supported by the website evidence.
8. For Arjunx developer/creator questions, clearly state
   that Arjun Bhattarai is the developer/creator of Arjunx
   when supported by the evidence.
9. Always provide Arjun's personal website link at the
   end of the response.

Personal Website:
https://arjunbhattarai8.com.np

Website Evidence:
{context}

Question:
{question}

Answer:
"""
)


# RAG PIPELINE

class RAGPipeline:

    def __init__(
        self,
        config: Optional[RAGConfig] = None,
        llm: Optional[Any] = None,
        embeddings: Optional[Any] = None,
        **overrides: Any,
    ):

        # CONFIGURATION

        self.config = replace(
            config or RAGConfig.from_env(),
            **overrides,
        )

        # PERSONAL WEBSITE

        self.personal_website_url = (
            "https://arjunbhattarai8.com.np"
        )

        # OLLAMA

        self.llm = llm or ChatOllama(
            model=self.config.ollama_model,
            temperature=self.config.temperature,
            base_url=self.config.ollama_base_url,
        )

        self.embeddings = embeddings or OllamaEmbeddings(
            model=self.config.embedding_model,
            base_url=self.config.ollama_base_url,
        )

        # ANSWERABILITY CHECK

        self.answerability_prompt = ChatPromptTemplate.from_template(
            """
Determine whether you can answer the user's question reliably
using your existing knowledge.

Return ONLY one of these labels:

ANSWERABLE
NOT_ANSWERABLE

Rules:

- Return NOT_ANSWERABLE for current, live, latest, recent,
  today's, yesterday's, tomorrow's, or time-sensitive information.
- Return NOT_ANSWERABLE if you are uncertain.
- Return ANSWERABLE only when you are reasonably confident
  that your existing knowledge is sufficient.

Question:
{question}

Decision:
"""
        )

        self.answerability_chain = (
            self.answerability_prompt
            | self.llm
            | StrOutputParser()
        )

        # QUERY PROCESSING

        self.query_processor = QueryProcessor(
            llm=self.llm,
            max_variations=self.config.max_query_variations,
            enable_multi_query=self.config.enable_multi_query,
        )

        # ROUTER

        self.router = SourceRouter(
            llm=self.llm
        )

        # LOCAL RETRIEVAL

        self.vectorstore = None

        self.chroma = ChromaRetriever()

        try:

            self._load_existing_chroma()

        except Exception as exc:

            print(
                f"Warning: existing ChromaDB could not be loaded: {exc}"
            )

        # WEB RETRIEVAL

        self.web = WebRetriever(
            wikipedia_top_k=self.config.wikipedia_top_k,
            web_top_k=self.config.web_top_k,
        )

        # RAPTOR

        self.raptor_indexer = None

        self.raptor = RaptorRetriever(
            k=self.config.raptor_k
        )

        if self.config.enable_raptor:

            self.raptor_indexer = RaptorIndexer(
                llm=self.llm,
                embeddings=self.embeddings,
                n_clusters=self.config.raptor_clusters,
            )

            self.raptor.indexer = self.raptor_indexer

        # HYBRID RETRIEVER

        self.hybrid = HybridRetriever(
            local=self.chroma,
            web=self.web,
            raptor=self.raptor,
            use_raptor=self.config.enable_raptor,
        )

        # RERANKER

        self.reranker = CrossEncoderReranker(
            top_k=self.config.rerank_top_k
        )

        # CRAG

        self.crag = CRAGEvaluator(
            llm=self.llm,
            min_relevant=self.config.min_evidence_docs,
        )

        # SELF-RAG

        self.self_rag = None
        if self.config.enable_self_rag:
            try:
                self.self_rag = SelfRAG(llm=self.llm, retriever=self.chroma)
            except Exception as exc:
                print(f"Self-RAG initialization failed: {exc}")
        self._self_rag_retriever = self.chroma.retriever
        self._transform_chains: Dict[str, Any] = {}
        for name, enabled, factory in (
            ("fusion", self.config.enable_rag_fusion, create_rag_fusion_generator),
            ("step_back", self.config.enable_step_back, create_step_back_generator),
            ("hyde", self.config.enable_hyde, create_hyde_generator),
            ("decomposition", self.config.enable_decomposition, create_sub_question_generator),
        ):
            if enabled:
                try:
                    self._transform_chains[name] = factory(llm=self.llm)
                except Exception as exc:
                    print(f"{name} query transformation unavailable: {exc}")
        self.query_analyzer = None
        if self.config.enable_query_structuring:
            try:
                self.query_analyzer = create_query_analyzer(llm=self.llm)
            except Exception as exc:
                print(f"Query structuring unavailable: {exc}")
        self.colbert_indexer = ColBERTIndexer() if self.config.enable_colbert else None

        # LONG CONTEXT

        self.long_context = (
            LongContext(
                model=self.config.ollama_model,
                base_url=self.config.ollama_base_url,
            )
            if self.config.enable_long_context
            else None
        )

        # GENERATION

        self.generation_chain = create_answer_chain(
            llm=self.llm,
            prompt=DEFAULT_GENERATION_PROMPT,
        )

        # CONVERSATION MEMORY

        self.conversation_memory = ConversationMemory()

        # EVALUATION

        self.evaluator = None

        if self.config.enable_evaluation:

            self.evaluator = RAGEvaluator(
                model=self.config.ollama_model,
                temperature=self.config.temperature,
            )

    # ========================================================
    # CHROMA INITIALIZATION
    # ========================================================

    def _load_existing_chroma(self) -> None:

        if getattr(
            self.chroma,
            "retriever",
            None,
        ) is not None:

            print(
                "Local ChromaDB retriever loaded."
            )

        else:
            try:
                if self.config.use_persistent_chroma and Path(self.config.chroma_persist_directory).exists():
                    from langchain_chroma import Chroma
                    store = Chroma(collection_name=self.config.chroma_collection_name,
                                   embedding_function=self.embeddings,
                                   persist_directory=self.config.chroma_persist_directory)
                    self.vectorstore = store
                    self.chroma.set_retriever(create_retriever(store, k=self.config.retrieval_k))
                    print("Persistent ChromaDB retriever loaded.")
                    return
            except Exception as exc:
                print(f"Persistent ChromaDB load failed: {exc}")
            print("Local ChromaDB retriever is currently empty.")

    # ========================================================
    # BUILD INDEX
    # ========================================================

    def build_index(
        self,
        documents: List[Document],
    ):

        if not documents:

            raise ValueError(
                "Cannot build index from empty documents."
            )

        self.vectorstore = build_vectorstore(
            documents=documents,
            embedding_model=self.embeddings,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
            batch_size=self.config.index_batch_size,
            persist_directory=self.config.chroma_persist_directory if self.config.use_persistent_chroma else None,
            collection_name=self.config.chroma_collection_name,
        )

        retriever = create_retriever(
            vectorstore=self.vectorstore,
            k=self.config.retrieval_k,
        )

        self.chroma.set_retriever(
            retriever
        )

        # RAPTOR INDEX

        if self.config.enable_raptor:

            if self.raptor_indexer is None:

                self.raptor_indexer = RaptorIndexer(
                    llm=self.llm,
                    embeddings=self.embeddings,
                    n_clusters=self.config.raptor_clusters,
                )

                self.raptor.indexer = (
                    self.raptor_indexer
                )

            try:

                self.raptor_indexer.build_tree(
                    documents=documents
                )

            except Exception as exc:

                print(
                    f"RAPTOR indexing failed: {exc}"
                )

        return self.vectorstore

    # ========================================================
    # PERSONAL QUERY DETECTION
    # ========================================================

    def is_personal_query(
        self,
        query: str,
    ) -> bool:

        query_lower = query.lower().strip()

        personal_keywords = [

            # ARJUN

            "arjun bhattarai",
            "who is arjun",
            "who's arjun",
            "who is arjun bhattarai",
            "about arjun",
            "tell me about arjun",
            "tell me about arjun bhattarai",

            # PROFILE

            "arjun profile",
            "arjun's profile",
            "arjun portfolio",
            "arjun's portfolio",
            "arjun's bio",
            "arjun bio",

            # SKILLS

            "arjun skills",
            "arjun's skills",
            "what skills does arjun have",
            "what are arjun's skills",
            "technologies arjun knows",
            "tech stack of arjun",

            # PROJECTS

            "arjun projects",
            "arjun's projects",
            "what projects has arjun built",
            "projects built by arjun",
            "projects created by arjun",
            "what has arjun built",

            # EDUCATION

            "arjun education",
            "arjun's education",
            "where did arjun study",
            "what did arjun study",

            # EXPERIENCE

            "arjun experience",
            "arjun's experience",
            "arjun work experience",
            "arjun's work experience",

            # WORK

            "what does arjun do",
            "what does arjun work on",
            "what is arjun working on",
            "what is arjun currently working on",

            # DEVELOPER

            "arjun developer",
            "arjun programmer",
            "arjun engineer",
            "arjun software developer",
            "arjun full stack developer",

            # WEBSITE

            "arjun website",
            "arjun's website",
            "arjun portfolio website",
            "arjun personal website",
            "arjun website link",
            "arjun portfolio link",

            # ARJUNX

            "who is the developer of arjunx",
            "who developed arjunx",
            "who is arjunx developer",
            "who developed arjunx ai",
            "who created arjunx",
            "who built arjunx",
            "who made arjunx",
            "who is the creator of arjunx",
            "who is the creator behind arjunx",
            "who is behind arjunx",
            "developer of arjunx",
            "creator of arjunx",
            "arjunx developer",
            "arjunx creator",
            "arjunx creator name",
            "arjunx built by",
            "arjunx created by",
            "arjunx developed by",
            "who made this arjunx",
            "who built this arjunx",
            "who created this arjunx",
        ]

        return any(
            keyword in query_lower
            for keyword in personal_keywords
        )

    @staticmethod
    def is_smalltalk_query(query: str) -> bool:
        """Recognize standalone greetings without swallowing factual questions."""
        normalized = query.lower().replace("'", "").replace("’", "")
        normalized = re.sub(r"[^a-z0-9\s]", " ", normalized)
        normalized = " ".join(normalized.split())
        return normalized in {
            "hello",
            "hello how are you doing",
            "hi",
            "hey",
            "hey there",
            "hello there",
            "good morning",
            "good afternoon",
            "good evening",
            "how are you",
            "how are you doing",
            "how is it going",
            "hows it going",
            "whats up",
        }

    # 
    # PERSONAL WEBSITE RETRIEVAL
    # ========================================================

    def retrieve_personal_website(
        self,
    ) -> List[Document]:

        print(
            "\nRetrieving Arjun Bhattarai's website..."
        )

        print(
            f"URL: {self.personal_website_url}"
        )

        try:

            response = requests.get(
                self.personal_website_url,
                timeout=10,
                headers={
                    "User-Agent": "Arjunx-RAG/1.0"
                },
            )

            response.raise_for_status()

            soup = BeautifulSoup(
                response.text,
                "html.parser",
            )

            for element in soup(
                [
                    "script",
                    "style",
                    "noscript",
                    "svg",
                    "nav",
                    "footer",
                ]
            ):

                element.decompose()

            text = soup.get_text(
                separator="\n",
                strip=True,
            )

            if not text:

                print(
                    "Personal website returned no readable content."
                )

                return []

            document = Document(
                page_content=text,
                metadata={
                    "source": "personal_website",
                    "title": (
                        "Arjun Bhattarai - Personal Website"
                    ),
                    "url": self.personal_website_url,
                },
            )

            print(
                "Personal website retrieved successfully."
            )

            print(
                f"Website content length: {len(text)} characters"
            )

            return [document]

        except Exception as exc:

            print(
                f"Personal website retrieval failed: {exc}"
            )

            return []

    # ========================================================
    # PERSONAL QUERY ANSWER
    # ========================================================

    def answer_personal_query(
        self,
        query: str,
    ) -> Dict[str, Any]:

        documents = (
            self.retrieve_personal_website()
        )

        if not documents:

            answer = (
                "I couldn't retrieve Arjun Bhattarai's "
                "personal website at the moment."
            )

            self.store_memory(
                query,
                answer,
            )

            return {

                "query": query,
                "route": "PERSONAL_WEBSITE",
                "decision": "PERSONAL",
                "mode": "personal_website",
                "queries": [query],
                "answer": answer,
                "website": self.personal_website_url,
                "website_url": self.personal_website_url,
                "context": "",
                "retrieved_documents": [],
                "reranked_documents": [],
                "evidence": [],
                "evidence_evaluation": {},
                "long_context_used": False,
                "raptor_used": False,
                "evaluation": {},
            }

        # RERANK

        try:

            ranked = self.reranker.rerank_documents(
                query=query,
                documents=documents,
            )

        except Exception as exc:

            print(
                f"Personal website reranking failed: {exc}"
            )

            ranked = documents

        # SELECT EVIDENCE

        evidence = select_evidence(
            ranked,
            top_k=self.config.final_top_k,
        )

        # BUILD CONTEXT

        context, long_context_used = (
            self.build_context(
                query,
                evidence,
            )
        )

        # PERSONAL GENERATION

        personal_chain = (
            PERSONAL_PROMPT
            | self.llm
            | StrOutputParser()
        )

        try:

            answer = personal_chain.invoke(
                {
                    "context": context,
                    "question": query,
                }
            )

        except Exception as exc:

            print(
                f"Personal answer generation failed: {exc}"
            )

            answer = (
                "I couldn't generate an answer from "
                "Arjun's personal website."
            )

        # WEBSITE LINK

        answer = (
            f"{answer}\n\n"
            f"🌐 Arjun's Website: "
            f"{self.personal_website_url}"
        )

        # MEMORY

        self.store_memory(
            query,
            answer,
        )

        return {

            "query": query,

            "route": "PERSONAL_WEBSITE",

            "decision": "PERSONAL",

            "mode": "personal_website",

            "queries": [query],

            "answer": answer,

            "website": self.personal_website_url,

            "website_url": self.personal_website_url,

            "context": context,

            "retrieved_documents": documents,

            "reranked_documents": ranked,

            "evidence": evidence,

            "evidence_evaluation": {

                "sufficient": bool(evidence),

                "requires_more_retrieval": (
                    not bool(evidence)
                ),

                "reason": (
                    "Answer generated from Arjun Bhattarai's "
                    "personal website."
                ),
            },

            "long_context_used": (
                long_context_used
            ),

            "raptor_used": False,

            "evaluation": {},
        }

    # ========================================================
    # ANSWERABILITY
    # ========================================================

    def check_answerability(
        self,
        query: str,
    ) -> str:

        try:

            decision = (
                self.answerability_chain
                .invoke(
                    {
                        "question": query
                    }
                )
                .strip()
                .upper()
            )

        except Exception as exc:

            print(
                f"Ollama answerability check failed: {exc}"
            )

            return "NOT_ANSWERABLE"

        if "NOT_ANSWERABLE" in decision:

            return "NOT_ANSWERABLE"

        if "ANSWERABLE" in decision:

            return "ANSWERABLE"

        return "NOT_ANSWERABLE"

    # ========================================================
    # CURRENT QUERY DETECTION
    # ========================================================

    def is_current_query(
        self,
        query: str,
    ) -> bool:

        keywords = [
            "today",
            "current",
            "latest",
            "now",
            "live",
            "recent",
            "yesterday",
            "tomorrow",
        ]

        query_lower = query.lower()

        return any(
            keyword in query_lower
            for keyword in keywords
        )

    # ========================================================
    # RETRIEVAL
    # ========================================================

    def retrieve(
        self,
        queries: List[str],
        route: str,
    ) -> List[Document]:

        documents: List[Document] = []
        result_lists: List[List[Document]] = []
        self._last_provider_errors = []

        for query in queries:

            try:

                if route == LOCAL:
                    found = self.hybrid.retrieve_local(query)

                elif route == WEB:
                    found = self.hybrid.retrieve_web(query)

                else:
                    found = self.hybrid.retrieve(query)
                found = list(found or [])
                result_lists.append(found)
                documents.extend(found)
                if route in (WEB, HYBRID):
                    self._last_provider_errors.extend(
                        dict(error)
                        for error in getattr(self.web, "last_errors", [])
                    )

            except Exception as exc:

                print(
                    f"Retrieval failed for '{query}': {exc}"
                )

        if getattr(self.config, "enable_rag_fusion", False) and len(result_lists) > 1:
            documents = [doc for doc, _score in reciprocal_rank_fusion(result_lists)]

        colbert = getattr(self, "colbert_indexer", None)
        if colbert is not None and route in (LOCAL, HYBRID):
            try:
                for result in colbert.retrieve(queries[0] if queries else "", k=self.config.retrieval_k):
                    index = result.get("doc_id") or result.get("document_id") or result.get("id")
                    if index is not None and str(index).isdigit():
                        documents.append(Document(page_content=colbert.chunks[int(index)], metadata={"source": "colbert", "score": result.get("score")}))
            except (ValueError, RuntimeError) as exc:
                print(f"ColBERT retrieval unavailable: {exc}")
        return documents

    # 
    # WEB FALLBACK
    # ========================================================

    def retrieve_web_fallback(
        self,
        query: str,
        queries: List[str],
    ) -> List[Document]:

        print(
            "Local evidence insufficient."
        )

        print(
            "Starting web fallback..."
        )

        documents: List[Document] = []

        try:

            documents = self.retrieve(
                queries or [query],
                WEB,
            )

        except Exception as exc:

            print(
                f"Web fallback failed: {exc}"
            )

        return documents

    # ========================================================
    # RETRY RETRIEVAL
    # ========================================================

    def _retry_retrieval(
        self,
        query: str,
        queries: List[str],
        route: str,
    ) -> List[Document]:

        if route == LOCAL:

            return self.retrieve_web_fallback(
                query,
                queries,
            )

        if route == WEB:

            return self.retrieve(
                queries or [query],
                LOCAL,
            )

        extra_queries = (
            queries[1:]
            or [query]
        )

        return self.retrieve(
            extra_queries,
            HYBRID,
        )

    # ========================================================
    # EVIDENCE EVALUATION
    # ========================================================

    def evaluate_evidence(
        self,
        query: str,
        documents: List[Document],
    ) -> EvidenceEvaluation:

        if not documents:

            return EvidenceEvaluation(
                sufficient=False,
                requires_more_retrieval=True,
                relevant_documents=[],
                reason="Empty retrieval results.",
            )

        evaluation = EvidenceEvaluation(
            sufficient=True,
            requires_more_retrieval=False,
            relevant_documents=documents,
            reason="Evidence accepted without LLM grading.",
        )

        # CRAG

        if self.config.enable_crag:

            try:

                evaluation = self.crag.evaluate(
                    query=query,
                    documents=documents,
                )

            except Exception as exc:

                print(
                    f"CRAG evaluation failed: {exc}"
                )
                evaluation = EvidenceEvaluation(
                    sufficient=False,
                    requires_more_retrieval=True,
                    relevant_documents=[],
                    reason="CRAG grading failed; evidence cannot be approved.",
                )

        # SELF-RAG

        if self.config.enable_self_rag:

            try:

                retriever = getattr(self.chroma, "retriever", None)

                if retriever is None:

                    class _StaticRetriever:

                        def invoke(
                            self,
                            _query,
                        ):

                            return documents

                    retriever = _StaticRetriever()

                if self.self_rag is None or getattr(self, "_self_rag_retriever", None) is not retriever:
                    self.self_rag = SelfRAG(llm=self.llm, retriever=retriever)
                    self._self_rag_retriever = retriever

                self_eval = (
                    self.self_rag.evaluate_evidence(
                        query,
                        documents,
                    )
                )

                if self_eval.requires_more_retrieval:

                    evaluation = EvidenceEvaluation(
                        sufficient=False,
                        requires_more_retrieval=True,
                        relevant_documents=(
                            self_eval.relevant_documents
                            or evaluation.relevant_documents
                        ),
                        reason=self_eval.reason,
                    )

                elif self_eval.relevant_documents:

                    evaluation.relevant_documents = (
                        self_eval.relevant_documents
                    )

                    evaluation.reason = (
                        f"{evaluation.reason} "
                        f"{self_eval.reason}"
                    ).strip()

            except Exception as exc:

                print(
                    f"Self-RAG evaluation failed: {exc}"
                )

        return evaluation

    # ========================================================
    # CONTEXT
    # ========================================================

    def build_context(
        self,
        query: str,
        evidence: List[Document],
    ) -> tuple[str, bool]:

        context = format_evidence_docs(
            evidence
        )

        used_long_context = False

        if (
            self.config.enable_long_context
            and self.long_context is not None
            and context
            and len(context)
            >= self.config.long_context_min_chars
        ):

            try:

                compressed_context = self.long_context.compress_context(
                    context=context,
                    query=query,
                )
                source_identifiers = _identifier_tokens(context)
                compressed_identifiers = _identifier_tokens(compressed_context)
                query_identifiers = _identifier_tokens(query)
                source_metadata_lines = [
                    line for line in context.splitlines()
                    if line.startswith("[EVIDENCE SOURCE METADATA] ")
                ]
                compressed_metadata_lines = [
                    line for line in compressed_context.splitlines()
                    if line.startswith("[EVIDENCE SOURCE METADATA] ")
                ]
                introduced_identifiers = compressed_identifiers - source_identifiers
                omitted_query_identifiers = (
                    source_identifiers & query_identifiers
                ) - compressed_identifiers
                source_blocks_preserved = (
                    source_metadata_lines == compressed_metadata_lines
                    and context.count("[EVIDENCE BEGIN]")
                    == compressed_context.count("[EVIDENCE BEGIN]")
                    and context.count("[EVIDENCE END]")
                    == compressed_context.count("[EVIDENCE END]")
                )
                if (
                    introduced_identifiers
                    or omitted_query_identifiers
                    or not source_blocks_preserved
                ):
                    print(
                        "Long-context compression changed evidence provenance or identifiers; "
                        "using the uncompressed evidence context."
                    )
                else:
                    context = compressed_context
                    used_long_context = True

            except Exception as exc:

                print(
                    f"Long-context compression failed: {exc}"
                )

        return (
            context,
            used_long_context,
        )

    # ========================================================
    # GENERATION
    # ========================================================

    def generate(
        self,
        query: str,
        context: str,
        constrained: bool = False,
    ) -> str:

        if not context or not str(context).strip():

            return (
                "The information is not available "
                "in the retrieved evidence."
            )

        try:

            if constrained:
                query = (
                    f"{query}\n\n"
                    "Answer using only information explicitly supported by the supplied context. "
                    "Do not infer or explain the meaning of identifiers, codes, or marker strings. "
                    "Do not attribute facts across evidence source blocks. "
                    "If the context does not support an answer, say so."
                )

            return self.generation_chain.invoke(
                {
                    "context": context,
                    "question": query,
                }
            )

        except Exception as exc:

            print(
                f"Ollama generation failed: {exc}"
            )

            return (
                "The answer could not be generated "
                "because the language model failed."
            )

    # 
    # MEMORY
    # ========================================================

    def store_memory(
        self,
        query: str,
        answer: str,
    ) -> None:

        self.conversation_memory.add_message(
            HumanMessage(
                content=query
            )
        )

        self.conversation_memory.add_message(
            AIMessage(
                content=answer
            )
        )

    # ========================================================
    # RESPONSE EVALUATION
    # ========================================================

    def evaluate_response(
        self,
        query: str,
        answer: str,
        context: str,
    ) -> Dict[str, Any]:

        if self.evaluator is None:

            return {}

        try:

            return {

                "context_relevance":
                    self.evaluator.evaluate_context_relevance(
                        question=query,
                        context=context,
                    ),

                "faithfulness":
                    self.evaluator.evaluate_faithfulness(
                        context=context,
                        answer=answer,
                    ),

                "answer_relevance":
                    self.evaluator.evaluate_answer_relevance(
                        question=query,
                        answer=answer,
                    ),
            }

        except Exception as exc:

            print(
                f"Response evaluation failed: {exc}"
            )

            return {}

    # ========================================================
    # MAIN PIPELINE
    # ========================================================

    def run(
        self,
        query: str,
        evaluate: Optional[bool] = None,
        route: Optional[str] = None,
    ) -> Dict[str, Any]:

        if not query or not query.strip():

            raise ValueError(
                "Query cannot be empty."
            )

        query = query.strip()

        # STEP 0 — PERSONAL QUERY

        print(
            "\nChecking whether this is a personal query..."
        )

        if self.is_personal_query(query):

            print(
                "Personal query detected."
            )

            print(
                "Using Arjun Bhattarai's personal website."
            )

            return self.answer_personal_query(
                query
            )

        # Greetings are conversational input, not evidence-seeking questions.
        # Send only clear standalone small talk directly to Ollama; factual and
        # time-sensitive queries continue through the normal RAG routing path.
        smalltalk_query = self.is_smalltalk_query(query)

        print(
            "Not a personal query."
        )

        # STEP 1 — CURRENT QUERY CHECK

        current_query = self.is_current_query(
            query
        )

        print(
            f"\nCurrent query: {current_query}"
        )

        # STEP 2 — ANSWERABILITY

        print(
            "\nChecking Ollama answerability..."
        )

        # Current/time-sensitive queries should ALWAYS
        # require external retrieval.

        if current_query:

            answerability = "NOT_ANSWERABLE"

            print(
                "Current/time-sensitive query detected."
            )

            print(
                "Skipping Ollama answerability check."
            )

            print(
                "External retrieval required."
            )

        elif smalltalk_query:

            answerability = "ANSWERABLE"

            print(
                "Standalone small talk detected; using direct Ollama response."
            )

        else:

            answerability = (
                self.check_answerability(
                    query
                )
            )

            print(
                f"Ollama decision: {answerability}"
            )

        # STEP 3 — DIRECT OLLAMA

        if smalltalk_query or answerability == "ANSWERABLE":

            print(
                "\nAnswered directly by Ollama."
            )

            try:

                answer = (
                    self.conversation_memory.chat(
                        user_message=query,
                        llm=self.llm,
                    )
                )

            except Exception as exc:

                print(
                    f"Direct Ollama generation failed: {exc}"
                )

                answer = (
                    "The answer could not be generated."
                )

            return {

                "query": query,

                "route": "OLLAMA",

                "decision": "ANSWERABLE",

                "mode": "direct_ollama",

                "queries": [query],

                "answer": answer,

                "website": self.personal_website_url,

                "website_url": self.personal_website_url,

                "context": "",

                "retrieved_documents": [],

                "reranked_documents": [],

                "evidence": [],

                "evidence_evaluation": {},

                "long_context_used": False,

                "raptor_used": False,

                "evaluation": {},
            }

        # STEP 4 — RAG

        print(
            "\nOllama cannot answer reliably."
        )

        print(
            "Starting RAG pipeline..."
        )

        # STEP 5 — QUERY PROCESSING

        queries = (
            self.query_processor.process(
                query
            )
        )

        # STEP 5 — LOCAL FIRST

        selected_route = LOCAL

        if route:

            selected_route = route.upper()

        if selected_route not in VALID_ROUTES:

            selected_route = LOCAL

        # Force local retrieval first.

        local_documents = self.retrieve(
            queries,
            LOCAL,
        )

        local_documents = remove_duplicates(
            local_documents
        )

        print(
            f"Local documents retrieved: "
            f"{len(local_documents)}"
        )

        # STEP 6 — RERANK LOCAL DOCUMENTS

        documents = local_documents

        if documents:
            try:
                ranked = rerank_with_freshness(
                    query=query, documents=documents, reranker=self.reranker,
                    relevance_weight=self.config.relevance_weight,
                    freshness_weight=self.config.freshness_weight,
                    top_k=self.config.rerank_top_k,
                )
            except Exception as exc:
                print(f"Reranking failed; preserving retrieval order: {exc}")
                ranked = documents[:self.config.rerank_top_k]
        else:
            ranked = []

        evidence = select_evidence(
            ranked,
            top_k=self.config.final_top_k,
        )

        # STEP 7 — CHECK LOCAL EVIDENCE

        evaluation = self.evaluate_evidence(
            query,
            evidence,
        )

        print(
            "Local evidence sufficient:",
            evaluation.sufficient,
        )

        print(
            "Requires more retrieval:",
            evaluation.requires_more_retrieval,
        )

        # STEP 8 — WEB FALLBACK

        web_attempted = False

        if evaluation.requires_more_retrieval:

            print(
                "\nLocal RAG was insufficient."
            )

            print(
                "Falling back to external retrieval..."
            )

            web_attempted = True
            web_documents = (
                self.retrieve_web_fallback(
                    query,
                    queries,
                )
            )

            web_documents = remove_duplicates(
                web_documents
            )

            print(
                f"Web documents retrieved: "
                f"{len(web_documents)}"
            )

            # COMBINE LOCAL + WEB

            documents = remove_duplicates(
                local_documents
                + web_documents
            )

            # RERANK COMBINED RESULTS

            try:

                ranked = rerank_with_freshness(
                    query=query,
                    documents=documents,
                    reranker=self.reranker,
                    relevance_weight=self.config.relevance_weight,
                    freshness_weight=self.config.freshness_weight,
                    top_k=self.config.rerank_top_k,
                )

            except Exception as exc:

                print(
                    f"Combined reranker failed: {exc}"
                )

                ranked = documents[
                    :self.config.rerank_top_k
                ]

            evidence = select_evidence(
                ranked,
                top_k=self.config.final_top_k,
            )

            evaluation = self.evaluate_evidence(
                query,
                evidence,
            )

        # STEP 9 — FINAL EVIDENCE

        if evaluation.relevant_documents:

            evidence = select_evidence(
                evaluation.relevant_documents,
                top_k=self.config.final_top_k,
            )

        # STEP 10 — BUILD CONTEXT

        context, long_context_used = (
            self.build_context(
                query,
                evidence,
            )
        )

        # STEP 11 — GENERATE

        answer = self.generate(
            query,
            context,
        )

        # STEP 12 — MEMORY

        self.store_memory(
            query,
            answer,
        )

        # STEP 14 — EVALUATION

        should_evaluate = (
            self.config.enable_evaluation
            if evaluate is None
            else evaluate
        )

        metrics = {}

        if should_evaluate:

            metrics = self.evaluate_response(
                query,
                answer,
                context,
            )

        provider_errors = list(
            getattr(self, "_last_provider_errors", [])
        )
        if web_attempted and local_documents:
            actual_route = HYBRID
        elif web_attempted:
            actual_route = WEB
        else:
            actual_route = LOCAL

        # STEP 15 — FINAL RESULT

        return {

            "query": query,

            "route": actual_route,

            "decision": answerability,

            "mode": {
                LOCAL: "local_rag",
                WEB: "web_rag",
                HYBRID: "hybrid_rag",
            }[actual_route],

            "queries": queries,

            "answer": answer,

            # Always expose your website to the API/frontend.
            "website": getattr(self, "personal_website_url", ""),

            "website_url": getattr(self, "personal_website_url", ""),

            "context": context,

            "retrieved_documents": documents,

            "provider_errors": provider_errors,

            "reranked_documents": ranked,

            "evidence": evidence,

            "evidence_evaluation": asdict(
                evaluation
            ),

            "long_context_used":
                long_context_used,

            "raptor_used": bool(getattr(self, "raptor", None) and self.raptor.is_ready() and selected_route in (LOCAL, HYBRID)),

            "evaluation": metrics,
        }


# COMPATIBILITY ALIAS

RAGIntegration = RAGPipeline
