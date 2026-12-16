"""Capa Gold (Medallion): Chunking document-aware, embeddings e índice vectorial FAISS."""

from __future__ import annotations

import datetime
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import faiss
import numpy as np
import requests

try:
    import torch
    from sentence_transformers import SentenceTransformer

    HAS_SENTENCE_TRANSFORMERS = True
except ImportError:  # pragma: no cover
    torch = None
    SentenceTransformer = None
    HAS_SENTENCE_TRANSFORMERS = False


EMBEDDING_MODEL_DEFAULT = "intfloat/multilingual-e5-base"
MAX_CHUNK_WORDS = 700
OVERLAP_WORDS = 120
MIN_CHUNK_WORDS = 40


@dataclass
class ChunkRecord:
    chunk_id: int
    source: str
    page_start: int
    page_end: int
    text: str


def _snap_end_to_sentence(words: list[str], start: int, end: int) -> int:
    """Ajusta el límite final al fin de oración más cercano dentro del último 15% de la ventana."""
    if end >= len(words):
        return end
    window_len = end - start
    min_snap = start + int(window_len * 0.85)
    for idx in range(end - 1, min_snap - 1, -1):
        if words[idx].endswith((".", ";", "!", "?")):
            return idx + 1
    return end


def make_page_chunks(
    page: dict,
    next_chunk_id: int,
    max_words: int = MAX_CHUNK_WORDS,
    overlap_words: int = OVERLAP_WORDS,
    min_words: int = MIN_CHUNK_WORDS,
) -> tuple[list[ChunkRecord], int]:
    """Divide una página Silver en fragmentos document-aware con solapamiento."""
    words = page["text"].split()
    if len(words) < min_words:
        return [], next_chunk_id

    chunks: list[ChunkRecord] = []
    start = 0
    while start < len(words):
        raw_end = min(start + max_words, len(words))
        end = _snap_end_to_sentence(words, start, raw_end)
        window = words[start:end]
        if len(window) >= min_words:
            chunks.append(
                ChunkRecord(
                    chunk_id=next_chunk_id,
                    source=page["source"],
                    page_start=page["page"],
                    page_end=page["page"],
                    text=" ".join(window),
                )
            )
            next_chunk_id += 1
        if end >= len(words):
            break
        start = max(end - overlap_words, start + 1)
    return chunks, next_chunk_id


def _embed_via_hf_router(texts: list[str], model_name: str, hf_token: str) -> np.ndarray:
    """Genera embeddings usando el Router API remoto de Hugging Face."""
    api_url = f"https://router.huggingface.co/hf-inference/models/{model_name}/pipeline/feature-extraction"
    headers = {"Authorization": f"Bearer {hf_token}"}
    embeddings_list: list[list[float]] = []
    batch_size = 32

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = None
        for attempt in range(4):
            response = requests.post(api_url, headers=headers, json={"inputs": batch}, timeout=30)
            if response.status_code == 200:
                break
            if response.status_code == 503:
                time.sleep(4)
                continue
            raise ValueError(f"HF Router HTTP {response.status_code}: {response.text}")

        if response is None or response.status_code != 200:
            raise ValueError("No se pudo obtener respuesta válida de Hugging Face Router API.")

        batch_emb = response.json()
        if isinstance(batch_emb, dict) and "error" in batch_emb:
            raise ValueError(f"HF API Error: {batch_emb['error']}")
        embeddings_list.extend(batch_emb)

    arr = np.array(embeddings_list, dtype="float32")
    faiss.normalize_L2(arr)
    return arr


def _embed_via_databricks(texts: list[str], host: str, token: str, endpoint: str) -> np.ndarray:
    """Genera embeddings usando un endpoint de Databricks Model Serving."""
    base = host.rstrip("/")
    url = f"{base}/serving-endpoints/{endpoint}/invocations"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    embeddings_list: list[list[float]] = []
    batch_size = 32

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        res = requests.post(url, headers=headers, json={"input": batch}, timeout=30)
        if res.status_code != 200:
            raise ValueError(f"Databricks Embeddings HTTP {res.status_code}: {res.text}")
        data = res.json()
        if "data" in data:
            embeddings_list.extend([item["embedding"] for item in data["data"]])
        elif "predictions" in data:
            embeddings_list.extend(data["predictions"])
        else:
            raise ValueError(f"Formato inesperado en Databricks embeddings: {list(data.keys())}")

    arr = np.array(embeddings_list, dtype="float32")
    faiss.normalize_L2(arr)
    return arr


def compute_passage_embeddings(
    chunks: list[ChunkRecord],
    embedding_model_name: str = EMBEDDING_MODEL_DEFAULT,
    prefer_remote: bool = False,
) -> tuple[np.ndarray, str]:
    """Calcula embeddings normalizados L2 para los fragmentos Gold."""
    passage_inputs = [f"passage: {chunk.text}" for chunk in chunks]

    databricks_host = os.getenv("DATABRICKS_HOST", "").strip()
    databricks_token = os.getenv("DATABRICKS_TOKEN", "").strip()
    databricks_emb = os.getenv("DATABRICKS_EMBEDDING_MODEL", "").strip()
    if databricks_host and databricks_token and databricks_emb:
        arr = _embed_via_databricks(passage_inputs, databricks_host, databricks_token, databricks_emb)
        return arr, f"databricks:{databricks_emb}"

    hf_token = os.getenv("HF_TOKEN", "").strip()
    if (prefer_remote or not HAS_SENTENCE_TRANSFORMERS) and hf_token and not hf_token.startswith("PON_TU_TOKEN"):
        try:
            arr = _embed_via_hf_router(passage_inputs, embedding_model_name, hf_token)
            return arr, f"hf_router:{embedding_model_name}"
        except Exception as exc:
            print(f"Advertencia: falló HF Router ({exc}). Intentando fallback local...", file=sys.stderr)

    if not HAS_SENTENCE_TRANSFORMERS or SentenceTransformer is None:
        raise RuntimeError(
            "No hay backend de embeddings disponible. Configura HF_TOKEN / DATABRICKS_EMBEDDING_MODEL "
            "o instala sentence-transformers."
        )

    device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
    encoder = SentenceTransformer(embedding_model_name, device=device)
    arr = encoder.encode(
        passage_inputs,
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=True,
    ).astype("float32")
    return arr, f"local:{embedding_model_name}"


def run_gold(
    silver_dir: Path,
    gold_dir: Path,
    rag_artifacts_dir: Path | None = None,
    embedding_model_name: str = EMBEDDING_MODEL_DEFAULT,
    prefer_remote_embeddings: bool = False,
    skip_embeddings: bool = False,
) -> dict:
    """Ejecuta la capa Gold: chunking, vectorización FAISS y sincronización de artefactos."""
    pages_path = silver_dir / "pages.jsonl"
    if not pages_path.exists():
        raise FileNotFoundError(
            f"No existe {pages_path}. Ejecuta primero la capa Silver."
        )

    gold_dir.mkdir(parents=True, exist_ok=True)
    pages: list[dict] = []
    with pages_path.open("r", encoding="utf-8") as pf:
        for line in pf:
            if line.strip():
                pages.append(json.loads(line))

    chunks: list[ChunkRecord] = []
    next_chunk_id = 0
    for page in pages:
        page_chunks, next_chunk_id = make_page_chunks(page, next_chunk_id)
        chunks.extend(page_chunks)

    chunks_path = gold_dir / "chunks.json"
    faiss_path = gold_dir / "sources.faiss"
    backend_used = "skipped"
    vector_dim = None

    if not skip_embeddings:
        embeddings, backend_used = compute_passage_embeddings(
            chunks,
            embedding_model_name=embedding_model_name,
            prefer_remote=prefer_remote_embeddings,
        )
        vector_dim = int(embeddings.shape[1])
        index = faiss.IndexFlatIP(vector_dim)
        index.add(embeddings)
        faiss.write_index(index, str(faiss_path))

    with chunks_path.open("w", encoding="utf-8") as cf:
        json.dump([asdict(c) for c in chunks], cf, ensure_ascii=False, indent=2)

    if rag_artifacts_dir is not None and not skip_embeddings:
        rag_artifacts_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(chunks_path, rag_artifacts_dir / "chunks.json")
        shutil.copy2(faiss_path, rag_artifacts_dir / "sources.faiss")

    gold_manifest = {
        "layer": "gold",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_silver_pages": len(pages),
        "total_chunks": len(chunks),
        "chunking_config": {
            "max_words": MAX_CHUNK_WORDS,
            "overlap_words": OVERLAP_WORDS,
            "min_words": MIN_CHUNK_WORDS,
        },
        "embedding_backend": backend_used,
        "vector_dimension": vector_dim,
        "chunks_file": str(chunks_path),
        "faiss_file": str(faiss_path) if faiss_path.exists() else None,
    }

    manifest_path = gold_dir / "gold_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as mf:
        json.dump(gold_manifest, mf, ensure_ascii=False, indent=2)

    return gold_manifest
