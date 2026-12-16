"""Recuperador vectorial FAISS sobre la capa Gold con soporte de embeddings remotos o locales."""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache

import faiss
import numpy as np
import requests
from fastapi import HTTPException

from src.config import EMBEDDING_MODEL_NAME, resolve_gold_paths
from src.rag.text_utils import corregir_pregunta

try:
    from sentence_transformers import SentenceTransformer

    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:  # pragma: no cover
    SentenceTransformer = None
    HAS_SENTENCE_TRANSFORMERS = False


@dataclass
class ChunkRecord:
    chunk_id: int
    source: str
    page_start: int
    page_end: int
    text: str


def citation_for(chunk: ChunkRecord) -> str:
    if chunk.page_start == chunk.page_end:
        return f"{chunk.source}, p. {chunk.page_start}"
    return f"{chunk.source}, pp. {chunk.page_start}-{chunk.page_end}"


def build_context(hits: list[dict]) -> str:
    blocks = []
    for item_number, hit in enumerate(hits, start=1):
        text = hit["text"][:2200]
        blocks.append(
            f"[Fuente {item_number}] {hit['citation']}\n"
            f"Similitud: {hit['score']:.3f}\n"
            f"{text}"
        )
    return "\n\n".join(blocks)


def _encode_query_remote(query_text: str) -> np.ndarray:
    """Genera el vector de consulta remotamente para ahorrar memoria RAM local."""
    databricks_host = (os.getenv("DATABRICKS_HOST") or "").strip()
    databricks_token = (os.getenv("DATABRICKS_TOKEN") or "").strip()
    databricks_emb = (os.getenv("DATABRICKS_EMBEDDING_MODEL") or "").strip()

    if databricks_host and databricks_token and databricks_emb:
        host = databricks_host if databricks_host.startswith("http") else f"https://{databricks_host}"
        url = f"{host.rstrip('/')}/serving-endpoints/{databricks_emb}/invocations"
        res = requests.post(
            url,
            headers={"Authorization": f"Bearer {databricks_token}", "Content-Type": "application/json"},
            json={"input": [query_text]},
            timeout=15,
        )
        if res.status_code == 200:
            data = res.json()
            vec = data["data"][0]["embedding"] if "data" in data else data["predictions"][0]
            arr = np.array([vec], dtype="float32")
            faiss.normalize_L2(arr)
            return arr

    hf_token = (os.getenv("HF_TOKEN") or "").strip()
    if not hf_token:
        raise ValueError("USE_LOCAL_EMBEDDINGS=false requiere HF_TOKEN o DATABRICKS_EMBEDDING_MODEL.")

    api_url = f"https://router.huggingface.co/hf-inference/models/{EMBEDDING_MODEL_NAME}/pipeline/feature-extraction"
    headers = {"Authorization": f"Bearer {hf_token}"}
    last_error: Exception | None = None

    for _ in range(4):
        try:
            response = requests.post(api_url, headers=headers, json={"inputs": query_text}, timeout=12)
            if response.status_code == 200:
                res_json = response.json()
                if isinstance(res_json, dict) and "error" in res_json:
                    raise ValueError(f"API Error: {res_json['error']}")
                arr = np.array([res_json], dtype="float32")
                faiss.normalize_L2(arr)
                return arr
            if response.status_code == 503:
                time.sleep(4)
                continue
            raise ValueError(f"HTTP {response.status_code}: {response.text}")
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout) as conn_err:
            last_error = conn_err
            time.sleep(2)

    if last_error:
        raise last_error
    raise ValueError("No se pudo obtener embedding remoto de consulta.")


class PassiBotRetriever:
    """Gestiona el índice FAISS, los fragmentos Gold y la vectorización de consultas."""

    def __init__(self) -> None:
        faiss_path, chunks_path = resolve_gold_paths()
        if not faiss_path.exists() or not chunks_path.exists():
            raise FileNotFoundError(
                "No se encontraron los archivos del índice vectorial (data/gold o rag_artifacts)."
            )

        self.index = faiss.read_index(str(faiss_path))
        with chunks_path.open("r", encoding="utf-8") as f:
            self.chunks = [ChunkRecord(**c) for c in json.load(f)]

        self.embedding_model = None
        use_local = (
            os.environ.get("USE_LOCAL_EMBEDDINGS", "true").lower() != "false"
            and not os.environ.get("RENDER")
        )
        if HAS_SENTENCE_TRANSFORMERS and SentenceTransformer is not None and use_local:
            try:
                self.embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
            except Exception as emb_err:
                print(f"Advertencia: No se pudo cargar el modelo local de embeddings: {emb_err}")

    def retrieve(
        self,
        question: str,
        top_k: int,
        weights: dict[str, float] | None = None,
        w_others: float = 1.0,
    ) -> list[dict]:
        try:
            normalized_q = corregir_pregunta(question)
            query_text = f"query: {normalized_q}"
            if self.embedding_model is not None:
                query_embedding = self.embedding_model.encode(
                    [query_text], normalize_embeddings=True, convert_to_numpy=True
                ).astype("float32")
            else:
                query_embedding = _encode_query_remote(query_text)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Error al generar embeddings de consulta: {exc}")

        scores, indices = self.index.search(query_embedding, top_k)
        hits = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or int(idx) >= len(self.chunks):
                continue
            chunk = self.chunks[int(idx)]

            weight = w_others
            if weights:
                source_lower = chunk.source.lower()
                for key, val in weights.items():
                    key_l = key.lower()
                    if key_l == "frac" and ("frac" in source_lower or "folleto" in source_lower):
                        weight = val
                        break
                    if key_l in source_lower:
                        weight = val
                        break

            hits.append(
                {
                    "original_score": float(score),
                    "score": float(score) * weight,
                    "source": chunk.source,
                    "page_start": chunk.page_start,
                    "page_end": chunk.page_end,
                    "text": chunk.text,
                    "citation": citation_for(chunk),
                }
            )

        hits.sort(key=lambda x: x["score"], reverse=True)
        return hits


@lru_cache(maxsize=1)
def get_retriever() -> PassiBotRetriever:
    """Retorna la instancia singleton del recuperador Gold."""
    return PassiBotRetriever()
