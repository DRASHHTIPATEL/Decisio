"""Decisio API: upload CSV, query with RAG."""
import logging
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from openai import APIError, RateLimitError
from pydantic import BaseModel

from rag import RAGEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Decisio",
    description="AI Decision Intelligence API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
use_ollama = os.getenv("USE_OLLAMA", "").strip().lower() in ("1", "true", "yes") or not api_key
ollama_base = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").strip()
ollama_embed = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text").strip()
ollama_chat = os.getenv("OLLAMA_CHAT_MODEL", "llama3.2").strip()

if use_ollama:
    logger.info("Using Ollama (no API key required): %s", ollama_base)
    rag = RAGEngine(
        openai_api_key=None,
        use_ollama=True,
        ollama_base_url=ollama_base,
        ollama_embed_model=ollama_embed,
        ollama_chat_model=ollama_chat,
    )
else:
    rag = RAGEngine(openai_api_key=api_key)


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    explanation: str
    key_insight: str
    suggested_action: str
    confidence_score: int
    sources_used: int = 0


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload")
async def upload_csv(file: UploadFile = File(...)) -> dict[str, Any]:
    """Accept CSV, parse with pandas, build FAISS index via RAG engine."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="File must be a CSV")
    if not use_ollama and not api_key:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY not set (or set USE_OLLAMA=true for local Ollama)")

    try:
        contents = await file.read()
        df = pd.read_csv(pd.io.common.BytesIO(contents))
    except Exception as e:
        logger.warning("CSV parse error: %s", e)
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {str(e)}")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV has no rows")

    try:
        summary = rag.build_index(df)
    except RateLimitError as e:
        msg = str(e).lower()
        if "quota" in msg or "insufficient_quota" in msg:
            raise HTTPException(
                status_code=402,
                detail="OpenAI quota exceeded. Use local Ollama: add USE_OLLAMA=true to backend/.env, then run 'ollama pull nomic-embed-text' and 'ollama pull llama3.2'.",
            )
        raise HTTPException(
            status_code=429,
            detail="OpenAI rate limit hit. Please wait a moment and try again.",
        )
    except APIError as e:
        logger.exception("OpenAI API error during upload: %s", e)
        raise HTTPException(status_code=502, detail=f"OpenAI API error: {e}")

    logger.info("Upload complete: %s rows", summary["rows"])
    return {
        "message": "CSV uploaded and indexed",
        "rows": summary["rows"],
        "columns": list(df.columns),
        "anomalies": summary.get("anomalies", []),
    }


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """RAG query: embed question, retrieve context, return structured insight."""
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    if rag.index is None:
        raise HTTPException(
            status_code=400,
            detail="No data loaded. Upload a CSV first.",
        )

    try:
        result = rag.query(request.query.strip())
    except RateLimitError as e:
        msg = str(e).lower()
        if "quota" in msg or "insufficient_quota" in msg:
            raise HTTPException(
                status_code=402,
                detail="OpenAI quota exceeded. Use Ollama: set USE_OLLAMA=true in backend/.env and run 'ollama pull nomic-embed-text' and 'ollama pull llama3.2'.",
            )
        raise HTTPException(status_code=429, detail="OpenAI rate limit. Wait a moment or use Ollama (USE_OLLAMA=true).")
    except APIError as e:
        logger.exception("OpenAI API error during query: %s", e)
        raise HTTPException(status_code=502, detail=f"OpenAI API error: {e}")

    return QueryResponse(
        explanation=result["explanation"],
        key_insight=result["key_insight"],
        suggested_action=result["suggested_action"],
        confidence_score=result["confidence_score"],
        sources_used=result.get("sources_used", 0),
    )
