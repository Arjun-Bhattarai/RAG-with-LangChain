"""Helpers for preserving retrieval source identity in document metadata."""

from pathlib import Path
from typing import Iterable


WEB_SOURCE_NAMES = {"web_search", "wikipedia"}
LOCAL_SOURCE_NAMES = {"local", "local_chroma", "chroma", "raptor", "colbert"}
LOCAL_FILE_SUFFIXES = {".txt", ".pdf", ".docx", ".md", ".html", ".csv"}


def classify_source(metadata: object) -> str:
    """Return ``local``, ``web``, or ``unknown`` without guessing by exclusion."""
    if not isinstance(metadata, dict):
        return "unknown"

    source_type = str(metadata.get("source_type", "")).strip().casefold()
    if source_type in {"local", "web"}:
        return source_type

    source = str(metadata.get("source", "")).strip().casefold()
    if source in WEB_SOURCE_NAMES:
        return "web"
    if source in LOCAL_SOURCE_NAMES:
        return "local"
    if "://" in source:
        return "unknown"
    if Path(source).suffix.casefold() in LOCAL_FILE_SUFFIXES:
        return "local"
    return "unknown"


def label_documents(documents: Iterable[object], source_type: str):
    """Attach the retrieval boundary's known source type to returned documents."""
    if source_type not in {"local", "web"}:
        raise ValueError("source_type must be 'local' or 'web'")

    labeled = []
    for document in documents or []:
        metadata = getattr(document, "metadata", None)
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        metadata["source_type"] = source_type
        document.metadata = metadata
        labeled.append(document)
    return labeled
