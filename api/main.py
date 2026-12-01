from pathlib import Path
import os

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes.chat import router as chat_router


app = FastAPI(
    title="Advanced RAG API",
    version="1.0.0"
)

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in os.getenv("CORS_ALLOW_ORIGINS", "").split(",") if origin.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# API
app.include_router(
    chat_router,
    prefix="/chat",
    tags=["chat"]
)


# Frontend
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app.mount(
    "/static",
    StaticFiles(directory=FRONTEND_DIR),
    name="static"
)


@app.get("/")
def home():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "checks": {"api": "ready"}}


@app.get("/ready")
def readiness():
    from api.routes.chat import get_rag_service
    try:
        service = get_rag_service()
        service.rag.llm.invoke("Reply with OK")
        return {"status": "ready", "checks": {"api": "ready", "ollama": "ready"}}
    except Exception:
        from fastapi import HTTPException
        raise HTTPException(status_code=503, detail={"status": "not_ready", "checks": {"ollama": "unavailable"}})
