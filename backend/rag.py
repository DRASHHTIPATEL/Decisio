"""RAG logic: build index from CSV, retrieve context, generate structured response."""
import json
import logging
from typing import Any

import faiss
import numpy as np
import pandas as pd
from openai import OpenAI

from embeddings import OLLAMA_EMBED_DIMENSION, EmbeddingService

logger = logging.getLogger(__name__)

RAG_PROMPT = (
    "You are an enterprise decision intelligence system. Analyze the retrieved business data context "
    "below and provide structured output in JSON format with exactly these keys:\n"
    "- explanation (string): clear summary of what the data shows\n"
    "- key_insight (string): the main takeaway\n"
    "- suggested_action (string): one concrete recommendation\n"
    "- confidence_score (number 0-100): how confident you are in this analysis\n\n"
    "Retrieved context:\n{context}\n\nUser question: {query}\n\n"
    "Respond with ONLY valid JSON, no markdown or extra text. Example format:\n"
    "{{\"explanation\": \"...\", \"key_insight\": \"...\", \"suggested_action\": \"...\", \"confidence_score\": 75}}"
)

FALLBACK_RESPONSE = {
    "explanation": "No relevant rows were found in the uploaded data for this query.",
    "key_insight": (
        "Upload a CSV with data related to your question, or rephrase your question to match the data columns."
    ),
    "suggested_action": (
        "Re-upload a CSV containing relevant business metrics, or ask a question that matches your data "
        "(e.g., column names, time ranges)."
    ),
    "confidence_score": 0,
}


def _rows_to_text(df: pd.DataFrame) -> list[str]:
    """Convert each row to a single text string for embedding."""
    texts = []
    for _, row in df.iterrows():
        parts = [f"{col}: {row[col]}" for col in df.columns]
        texts.append(" | ".join(str(p) for p in parts))
    return texts


def detect_anomaly_drop(series: pd.Series, threshold_pct: float = 0.3) -> list[dict[str, Any]]:
    """
    Simple anomaly detection: flag large drops between consecutive values.
    Returns list of {"index": i, "prev": v1, "current": v2, "drop_pct": pct}.
    """
    anomalies = []
    try:
        numeric = pd.to_numeric(series, errors="coerce").dropna()
        if len(numeric) < 2:
            return anomalies
        prev = numeric.iloc[0]
        for i in range(1, len(numeric)):
            curr = numeric.iloc[i]
            if prev != 0:
                drop_pct = (prev - curr) / prev
                if drop_pct >= threshold_pct:
                    anomalies.append({
                        "index": int(numeric.index[i]),
                        "prev": float(prev),
                        "current": float(curr),
                        "drop_pct": round(float(drop_pct) * 100, 2),
                    })
            prev = curr
    except Exception as e:
        logger.warning("Anomaly detection failed: %s", e)
    return anomalies


class RAGEngine:
    """Build FAISS index from CSV, retrieve, and generate LLM response (OpenAI or Ollama)."""

    def __init__(
        self,
        openai_api_key: str | None = None,
        *,
        use_ollama: bool = False,
        ollama_base_url: str = "http://localhost:11434/v1",
        ollama_embed_model: str = "nomic-embed-text",
        ollama_chat_model: str = "llama3.2",
    ):
        if use_ollama:
            self.embedding_service = EmbeddingService(
                api_key="ollama",
                base_url=ollama_base_url,
                model=ollama_embed_model,
                dimension=OLLAMA_EMBED_DIMENSION,
            )
            self.llm_client = OpenAI(api_key="ollama", base_url=ollama_base_url)
            self._chat_model = ollama_chat_model
            logger.info("RAG using Ollama: embed=%s, chat=%s", ollama_embed_model, ollama_chat_model)
        else:
            self.embedding_service = EmbeddingService(api_key=openai_api_key)
            self.llm_client = OpenAI(api_key=openai_api_key)
            self._chat_model = "gpt-4o-mini"
        self.index: faiss.IndexFlatL2 | None = None
        self.rows_text: list[str] = []
        self.df: pd.DataFrame | None = None
        self.dimension = self.embedding_service.dimension

    def build_index(self, df: pd.DataFrame) -> dict[str, Any]:
        """
        Convert CSV rows to embeddings and build FAISS index.
        Returns summary with row count and optional anomaly hints.
        """
        self.df = df
        self.rows_text = _rows_to_text(df)
        if not self.rows_text:
            logger.warning("No rows to embed")
            self.index = None
            return {"rows": 0, "anomalies": []}

        embeddings = self.embedding_service.embed_texts(self.rows_text)
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index.add(embeddings)
        logger.info("Built FAISS index with %s rows", len(self.rows_text))

        # Simple anomaly check on each column
        anomalies = []
        for col in df.columns:
            anom = detect_anomaly_drop(df[col], threshold_pct=0.3)
            anomalies.extend([{**a, "column": col} for a in anom])
        if anomalies:
            logger.info("Detected %s potential anomalies (large drops)", len(anomalies))

        return {"rows": len(self.rows_text), "anomalies": anomalies[:10]}

    def retrieve(self, query: str, top_k: int = 5) -> list[str]:
        """Embed query, search FAISS, return top-k row texts."""
        if self.index is None or not self.rows_text:
            return []
        q_emb = self.embedding_service.embed_query(query)
        _, indices = self.index.search(q_emb, min(top_k, len(self.rows_text)))
        return [self.rows_text[int(i)] for i in indices[0] if 0 <= int(i) < len(self.rows_text)]

    def query(self, user_query: str, top_k: int = 5) -> dict[str, Any]:
        """
        RAG: retrieve context, augment prompt, call LLM, return structured JSON.
        Falls back to FALLBACK_RESPONSE if no context.
        """
        context_list = self.retrieve(user_query, top_k=top_k)
        context = "\n".join(context_list) if context_list else ""

        if not context.strip():
            logger.info("No relevant context for query; returning fallback")
            return {**FALLBACK_RESPONSE, "sources_used": 0}

        prompt = RAG_PROMPT.format(context=context, query=user_query)
        try:
            response = self.llm_client.chat.completions.create(
                model=self._chat_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
            )
            raw = response.choices[0].message.content.strip()
            # Strip markdown code block if present
            if raw.startswith("```"):
                raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
            out = json.loads(raw)
            # Normalize keys and ensure confidence_score is int
            result = {
                "explanation": out.get("explanation", ""),
                "key_insight": out.get("key_insight", ""),
                "suggested_action": out.get("suggested_action", ""),
                "confidence_score": int(out.get("confidence_score", 0)),
                "sources_used": len(context_list),
            }
            logger.info("RAG response generated with confidence %s", result["confidence_score"])
            return result
        except (json.JSONDecodeError, IndexError, KeyError) as e:
            logger.exception("LLM response parse error: %s", e)
            return {**FALLBACK_RESPONSE, "sources_used": len(context_list)}
