import json
from typing import Any, List, Optional
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import ChatOllama
from src.utils.sources import classify_source


def format_docs(docs: List[Document]) -> str:
    """Format a list of documents into a single string context."""
    if not docs:
        return ""
    parts = []
    for doc in docs:
        content = getattr(doc, "page_content", None)
        if content is None:
            content = str(doc)
        text = str(content).strip()
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def format_evidence_docs(docs: List[Document]) -> str:
    """Format evidence as source-labeled blocks for the integrated RAG context."""
    parts = []
    for doc in docs or []:
        content = str(getattr(doc, "page_content", "") or "").strip()
        if not content:
            continue

        metadata = getattr(doc, "metadata", {})
        metadata = metadata if isinstance(metadata, dict) else {}
        source = metadata.get("source")
        source_name = str(source or "unknown")
        source_type = classify_source(metadata)
        source_info = {"source_type": source_type, "source": source_name}
        for key in ("title", "url"):
            value = metadata.get(key)
            if value not in (None, ""):
                source_info[key] = str(value)

        metadata_line = "[EVIDENCE SOURCE METADATA] " + json.dumps(
            source_info,
            ensure_ascii=False,
            sort_keys=True,
        )
        parts.append(
            "[EVIDENCE BEGIN]\n"
            f"{metadata_line}\n"
            "CONTENT:\n"
            f"{content}\n"
            "[EVIDENCE END]"
        )
    return "\n\n".join(parts)


RAG_PROMPT_TEMPLATE = """You are an assistant for question-answering tasks.

Use the following retrieved context to answer the question. Evidence is
separated into source-labeled blocks.

- Keep each factual claim attributed to the block that supports it.
- Do not combine facts from different blocks to infer identity or a relationship.
- If asked what a local marker means, use only the local evidence block for that claim.

If you don't know the answer, just say you don't know.

Context:
{context}

Question:
{question}

Answer:
"""

DEFAULT_GENERATION_PROMPT = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

CONTEXT_ONLY_PROMPT_TEMPLATE = """Answer the question based only on the following context.

Context:
{context}

Question:
{question}
"""

CONTEXT_ONLY_PROMPT = ChatPromptTemplate.from_template(CONTEXT_ONLY_PROMPT_TEMPLATE)


def create_generation_chain(
    retriever: Any,
    llm: Optional[Any] = None,
    prompt: Optional[ChatPromptTemplate] = None,
):
    """Create a RAG generation chain that formats retrieved documents and invokes LLM."""
    if llm is None:
        llm = ChatOllama(model="llama3:latest", temperature=0)
    if prompt is None:
        prompt = DEFAULT_GENERATION_PROMPT

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


def create_answer_chain(
    llm: Optional[Any] = None,
    prompt: Optional[ChatPromptTemplate] = None,
):
    """Create a generation chain that answers from already-built context."""
    if llm is None:
        llm = ChatOllama(model="llama3:latest", temperature=0)
    if prompt is None:
        prompt = DEFAULT_GENERATION_PROMPT
    return prompt | llm | StrOutputParser()
