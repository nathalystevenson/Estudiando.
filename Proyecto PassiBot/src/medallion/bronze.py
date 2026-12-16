"""Capa Bronze (Medallion): Ingesta cruda, auditoría y deduplicación por SHA-256."""

from __future__ import annotations

import datetime
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None


@dataclass
class BronzeDocumentRecord:
    doc_id: str
    file_name: str
    source_path: str
    raw_copy_path: str | None
    size_bytes: int
    modified_at: str
    ingested_at: str
    sha256: str
    page_count: int | None
    is_native_pdf: bool
    is_duplicate: bool
    duplicate_of: str | None = None


def compute_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Calcula el hash SHA-256 de un archivo binario en streaming."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as f:
        while chunk := f.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def inspect_native_pdf(pdf_path: Path, sample_pages: int = 5) -> tuple[int | None, bool]:
    """Verifica el conteo de páginas y si el PDF contiene texto nativo seleccionable."""
    if fitz is None:
        return None, True

    try:
        with fitz.open(pdf_path) as doc:
            page_count = len(doc)
            checked = min(page_count, sample_pages)
            has_text = any(len(doc[i].get_text("text").strip()) >= 20 for i in range(checked))
            return page_count, has_text
    except Exception:
        return None, False


def run_bronze(
    source_dir: Path,
    bronze_dir: Path,
    copy_raw: bool = False,
) -> dict:
    """Ejecuta la capa Bronze: registra metadatos, valida PDFs nativos y deduplica."""
    bronze_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = bronze_dir / "raw"
    if copy_raw:
        raw_dir.mkdir(parents=True, exist_ok=True)

    pdf_files = sorted(source_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No se encontraron archivos PDF en {source_dir}")

    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    seen_hashes: dict[str, str] = {}
    records: list[BronzeDocumentRecord] = []
    total_pages = 0
    total_bytes = 0

    for pdf_path in pdf_files:
        sha256 = compute_sha256(pdf_path)
        is_duplicate = sha256 in seen_hashes
        duplicate_of = seen_hashes.get(sha256)
        if not is_duplicate:
            seen_hashes[sha256] = pdf_path.name

        page_count, is_native_pdf = inspect_native_pdf(pdf_path)
        if page_count and not is_duplicate:
            total_pages += page_count

        stat = pdf_path.stat()
        if not is_duplicate:
            total_bytes += stat.st_size

        raw_copy_path: str | None = None
        if copy_raw and not is_duplicate:
            dest_path = raw_dir / pdf_path.name
            if not dest_path.exists() or compute_sha256(dest_path) != sha256:
                shutil.copy2(pdf_path, dest_path)
            raw_copy_path = str(dest_path)

        records.append(
            BronzeDocumentRecord(
                doc_id=sha256[:12],
                file_name=pdf_path.name,
                source_path=str(pdf_path),
                raw_copy_path=raw_copy_path,
                size_bytes=stat.st_size,
                modified_at=datetime.datetime.fromtimestamp(
                    stat.st_mtime, tz=datetime.timezone.utc
                ).isoformat(),
                ingested_at=now_iso,
                sha256=sha256,
                page_count=page_count,
                is_native_pdf=is_native_pdf,
                is_duplicate=is_duplicate,
                duplicate_of=duplicate_of,
            )
        )

    manifest = {
        "layer": "bronze",
        "generated_at": now_iso,
        "source_dir": str(source_dir),
        "copy_raw": copy_raw,
        "total_files_scanned": len(records),
        "unique_documents": len(seen_hashes),
        "duplicates_skipped": sum(1 for r in records if r.is_duplicate),
        "total_pages_detected": total_pages,
        "total_size_mb": round(total_bytes / (1024 * 1024), 2),
        "documents": [asdict(r) for r in records],
    }

    manifest_path = bronze_dir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    jsonl_path = bronze_dir / "documents_metadata.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

    return manifest
