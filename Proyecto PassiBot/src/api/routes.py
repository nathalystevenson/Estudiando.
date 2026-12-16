"""Rutas FastAPI de PassiBot (/health, /chat, /feedback y frontend estático)."""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

from src.config import (
    BRONZE_DIR,
    CANONICAL_ABSTENTION,
    FEEDBACK_FILE,
    FRONTEND_DIR,
    GOLD_DIR,
    SILVER_DIR,
    configure_network,
)
from src.llm.client import generate_answer, get_active_provider_info
from src.llm.schemas import ChatRequest, FeedbackRequest
from src.rag.retriever import build_context, get_retriever


def _read_manifest_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def create_app() -> FastAPI:
    """Construye e inicializa la aplicación FastAPI de PassiBot."""
    configure_network()
    application = FastAPI(title="PassiBot API")

    @application.get("/health")
    def api_health():
        retriever = get_retriever()
        provider, model = get_active_provider_info()
        bronze = _read_manifest_summary(BRONZE_DIR / "manifest.json")
        silver = _read_manifest_summary(SILVER_DIR / "silver_manifest.json")
        gold = _read_manifest_summary(GOLD_DIR / "gold_manifest.json")

        return {
            "status": "ok",
            "llm_provider": provider,
            "llm_model": model,
            "local_embeddings_loaded": retriever.embedding_model is not None,
            "total_chunks": len(retriever.chunks),
            "faiss_vectors": int(retriever.index.ntotal),
            "medallion": {
                "bronze_documents": bronze.get("unique_documents") if bronze else 0,
                "silver_pages": silver.get("total_pages_extracted") if silver else 0,
                "gold_chunks": gold.get("total_chunks") if gold else len(retriever.chunks),
            },
        }

    @application.post("/chat")
    def api_chat(req: ChatRequest):
        question = req.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía.")

        retriever = get_retriever()
        hits = retriever.retrieve(
            question,
            top_k=req.top_k,
            weights=req.weights,
            w_others=req.w_others,
        )
        if not hits or hits[0]["score"] < req.min_score:
            return {
                "answer": CANONICAL_ABSTENTION,
                "hits": [],
            }

        context = build_context(hits)
        resolution = generate_answer(question, context, req.knowledge_level)

        if not resolution.es_respondible or CANONICAL_ABSTENTION.lower() in resolution.respuesta.lower():
            return {
                "answer": CANONICAL_ABSTENTION,
                "hits": [],
            }

        return {
            "answer": resolution.respuesta,
            "citas": resolution.citas,
            "hits": hits,
        }

    @application.post("/feedback")
    def api_feedback(req: FeedbackRequest):
        file_exists = FEEDBACK_FILE.exists()
        try:
            with open(FEEDBACK_FILE, mode="a", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                if not file_exists:
                    writer.writerow(["timestamp", "liked", "message_text"])
                writer.writerow(
                    [
                        datetime.datetime.now().isoformat(),
                        req.liked,
                        req.message_text,
                    ]
                )
            return {"status": "success", "message": "Feedback registrado con éxito."}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Error al registrar feedback: {exc}")

    @application.get("/")
    def get_index():
        return FileResponse(str(FRONTEND_DIR / "index.html"))

    @application.get("/style.css")
    def get_style():
        return FileResponse(str(FRONTEND_DIR / "style.css"))

    @application.get("/script.js")
    def get_script():
        return FileResponse(str(FRONTEND_DIR / "script.js"))

    return application


app = create_app()
