from fastapi import APIRouter, HTTPException

from api.schemas.chat import ChatRequest, ChatResponse
from api.services.rag_service import RAGService


router = APIRouter()
rag_service = None


def get_rag_service():
    global rag_service
    if rag_service is None:
        rag_service = RAGService()
    return rag_service


@router.post("/", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:
        result = get_rag_service().query(request.query)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=503, detail="RAG service is temporarily unavailable") from exc

    return ChatResponse(
        answer=result["answer"],
        route=result["route"],
        queries=result["queries"]
    )
