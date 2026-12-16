"""Orquestador del pipeline Medallion (Bronze -> Silver -> Gold) para PassiBot."""

from __future__ import annotations

import datetime
import json
import shutil
from pathlib import Path

from dotenv import load_dotenv

from src.config import BASE_DIR as CONFIG_BASE_DIR, SOURCE_DIR as CONFIG_SOURCE_DIR
from src.medallion.bronze import run_bronze
from src.medallion.gold import (
    EMBEDDING_MODEL_DEFAULT,
    MAX_CHUNK_WORDS,
    MIN_CHUNK_WORDS,
    OVERLAP_WORDS,
    run_gold,
)
from src.medallion.silver import run_silver


def sync_gold_from_existing_artifacts(
    gold_dir: Path,
    rag_artifacts_dir: Path,
) -> dict:
    """Sincroniza artefactos FAISS existentes hacia data/gold sin recalcular embeddings."""
    src_faiss = rag_artifacts_dir / "sources.faiss"
    src_chunks = rag_artifacts_dir / "chunks.json"
    if not src_faiss.exists() or not src_chunks.exists():
        raise FileNotFoundError("No existen artefactos previos en rag_artifacts/ para sincronizar.")

    gold_dir.mkdir(parents=True, exist_ok=True)
    dst_faiss = gold_dir / "sources.faiss"
    dst_chunks = gold_dir / "chunks.json"

    shutil.copy2(src_faiss, dst_faiss)
    shutil.copy2(src_chunks, dst_chunks)

    with dst_chunks.open("r", encoding="utf-8") as f:
        chunks_data = json.load(f)

    import faiss

    idx = faiss.read_index(str(dst_faiss))
    manifest = {
        "layer": "gold",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_mode": "synced_from_rag_artifacts",
        "total_chunks": len(chunks_data),
        "chunking_config": {
            "max_words": MAX_CHUNK_WORDS,
            "overlap_words": OVERLAP_WORDS,
            "min_words": MIN_CHUNK_WORDS,
        },
        "embedding_backend": f"precomputed:{EMBEDDING_MODEL_DEFAULT}",
        "vector_dimension": int(idx.d),
        "faiss_vectors": int(idx.ntotal),
        "chunks_file": str(dst_chunks),
        "faiss_file": str(dst_faiss),
    }

    with (gold_dir / "gold_manifest.json").open("w", encoding="utf-8") as mf:
        json.dump(manifest, mf, ensure_ascii=False, indent=2)
    return manifest


def run_pipeline(
    base_dir: Path,
    stage: str = "all",
    copy_raw: bool = False,
    prefer_remote_embeddings: bool = False,
    skip_embeddings: bool = False,
) -> dict:
    """Ejecuta una etapa específica o el pipeline Medallion completo."""
    load_dotenv(dotenv_path=base_dir / ".env")

    source_dir = CONFIG_SOURCE_DIR if base_dir == CONFIG_BASE_DIR else (base_dir / "sources")
    data_dir = base_dir / "data"
    bronze_dir = data_dir / "bronze"
    silver_dir = data_dir / "silver"
    gold_dir = data_dir / "gold"
    rag_artifacts_dir = base_dir / "rag_artifacts"

    results: dict = {}

    if stage in ("bronze", "all"):
        print("[BRONZE] Iniciando ingesta cruda y hash SHA-256...")
        results["bronze"] = run_bronze(source_dir=source_dir, bronze_dir=bronze_dir, copy_raw=copy_raw)
        print(
            f"[BRONZE] OK: {results['bronze']['unique_documents']} documentos únicos, "
            f"{results['bronze']['total_pages_detected']} páginas ({results['bronze']['total_size_mb']} MB)."
        )

    if stage in ("silver", "all"):
        print("[SILVER] Extrayendo, limpiando y estructurando páginas...")
        results["silver"] = run_silver(bronze_dir=bronze_dir, silver_dir=silver_dir)
        print(
            f"[SILVER] OK: {results['silver']['total_pages_extracted']} páginas extraídas, "
            f"{results['silver']['pages_with_tables']} con tablas detectadas."
        )

    if stage in ("gold", "all"):
        print("[GOLD] Ejecutando chunking document-aware y vectorización FAISS...")
        results["gold"] = run_gold(
            silver_dir=silver_dir,
            gold_dir=gold_dir,
            rag_artifacts_dir=rag_artifacts_dir,
            prefer_remote_embeddings=prefer_remote_embeddings,
            skip_embeddings=skip_embeddings,
        )
        print(
            f"[GOLD] OK: {results['gold']['total_chunks']} chunks "
            f"(backend: {results['gold']['embedding_backend']})."
        )

    if stage == "sync-gold":
        print("[GOLD] Sincronizando índice FAISS existente hacia data/gold/...")
        results["gold"] = sync_gold_from_existing_artifacts(
            gold_dir=gold_dir,
            rag_artifacts_dir=rag_artifacts_dir,
        )
        print(
            f"[GOLD] OK: {results['gold']['total_chunks']} chunks sincronizados "
            f"({results['gold']['faiss_vectors']} vectores {results['gold']['vector_dimension']}d)."
        )

    return results
