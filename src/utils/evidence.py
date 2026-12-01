from typing import List

from langchain_core.documents import Document


from src.utils.sources import classify_source


def select_evidence(
    documents: List[Document],
    top_k: int = 5,
) -> List[Document]:
    """Keep the top-k ranked documents as generation evidence."""
    if not documents:
        return []
    k = max(int(top_k), 0)
    return documents[:k]


def select_hybrid_evidence(
    approved_documents: List[Document],
    top_k: int = 5,
) -> List[Document]:
    """Keep the best approved local result alongside top-ranked approved results."""
    if not approved_documents:
        return []

    k = max(int(top_k), 0)
    if k == 0:
        return []

    local_document = next(
        (
            document
            for document in approved_documents
            if classify_source(getattr(document, "metadata", {})) == "local"
        ),
        None,
    )
    if local_document is None or local_document in approved_documents[:k]:
        return approved_documents[:k]

    selected_ids = {id(local_document)}
    for document in approved_documents:
        if document is local_document:
            continue
        selected_ids.add(id(document))
        if len(selected_ids) >= k:
            break

    # Keep ranked order among selected documents.
    return [document for document in approved_documents if id(document) in selected_ids]
