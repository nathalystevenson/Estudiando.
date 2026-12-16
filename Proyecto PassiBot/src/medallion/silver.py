"""Capa Silver (Medallion): Extracción de texto, normalización y preservación estructural."""

from __future__ import annotations

import datetime
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:  # pragma: no cover
    fitz = None


@dataclass
class SilverPageRecord:
    doc_id: str
    sha256: str
    source: str
    page: int
    text: str
    char_count: int
    word_count: int
    has_table: bool
    page_marker: str


def clean_pdf_text(text: str) -> str:
    """Normaliza caracteres nulos, une palabras cortadas por guion y limpia espacios."""
    text = text.replace("\x00", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_table_structure(raw_text: str) -> bool:
    """Heurística simple para detectar líneas tabulares (dosis, códigos FRAC, columnas)."""
    table_lines = 0
    for line in raw_text.splitlines():
        if re.search(r"\S+\s{3,}\S+", line) or "|" in line:
            table_lines += 1
    return table_lines >= 3


def extract_document_pages(doc_entry: dict, min_chars: int = 80) -> list[SilverPageRecord]:
    """Extrae y normaliza páginas válidas desde un documento registrado en Bronze."""
    if fitz is None:
        raise RuntimeError(
            "PyMuPDF (pymupdf) es requerido para ejecutar la capa Silver. "
            "Instala con: pip install pymupdf"
        )

    pdf_path = Path(doc_entry.get("raw_copy_path") or doc_entry["source_path"])
    records: list[SilverPageRecord] = []

    with fitz.open(pdf_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            raw_text = page.get_text("text", sort=True)
            cleaned = clean_pdf_text(raw_text)
            if len(cleaned) < min_chars:
                continue

            records.append(
                SilverPageRecord(
                    doc_id=doc_entry["doc_id"],
                    sha256=doc_entry["sha256"],
                    source=doc_entry["file_name"],
                    page=page_index,
                    text=cleaned,
                    char_count=len(cleaned),
                    word_count=len(cleaned.split()),
                    has_table=detect_table_structure(raw_text),
                    page_marker=f"== page {page_index} ==",
                )
            )

    return records


def run_silver(
    bronze_dir: Path,
    silver_dir: Path,
    min_chars: int = 80,
    write_doc_texts: bool = True,
) -> dict:
    """Ejecuta la capa Silver leyendo el manifiesto Bronze y generando páginas estructuradas."""
    manifest_path = bronze_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No existe manifiesto Bronze en {manifest_path}. Ejecuta primero la capa Bronze."
        )

    with manifest_path.open("r", encoding="utf-8") as f:
        bronze_manifest = json.load(f)

    silver_dir.mkdir(parents=True, exist_ok=True)
    docs_text_dir = silver_dir / "documents"
    if write_doc_texts:
        docs_text_dir.mkdir(parents=True, exist_ok=True)

    all_pages: list[SilverPageRecord] = []
    doc_summaries: list[dict] = []

    for doc_entry in bronze_manifest["documents"]:
        if doc_entry.get("is_duplicate"):
            continue
        if not doc_entry.get("is_native_pdf", True):
            doc_summaries.append(
                {
                    "source": doc_entry["file_name"],
                    "status": "skipped_non_native",
                    "pages_extracted": 0,
                }
            )
            continue

        doc_pages = extract_document_pages(doc_entry, min_chars=min_chars)
        all_pages.extend(doc_pages)

        if write_doc_texts and doc_pages:
            doc_txt_path = docs_text_dir / f"{Path(doc_entry['file_name']).stem}.txt"
            with doc_txt_path.open("w", encoding="utf-8") as tf:
                for p in doc_pages:
                    tf.write(f"\n== page {p.page} ==\n{p.text}\n")

        doc_summaries.append(
            {
                "doc_id": doc_entry["doc_id"],
                "source": doc_entry["file_name"],
                "status": "processed",
                "pages_extracted": len(doc_pages),
                "total_words": sum(p.word_count for p in doc_pages),
                "pages_with_tables": sum(1 for p in doc_pages if p.has_table),
            }
        )

    pages_jsonl_path = silver_dir / "pages.jsonl"
    with pages_jsonl_path.open("w", encoding="utf-8") as pf:
        for p in all_pages:
            pf.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")

    silver_manifest = {
        "layer": "silver",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "bronze_generated_at": bronze_manifest.get("generated_at"),
        "documents_processed": len([d for d in doc_summaries if d["status"] == "processed"]),
        "total_pages_extracted": len(all_pages),
        "total_words": sum(p.word_count for p in all_pages),
        "pages_with_tables": sum(1 for p in all_pages if p.has_table),
        "pages_file": str(pages_jsonl_path),
        "documents": doc_summaries,
    }

    silver_manifest_path = silver_dir / "silver_manifest.json"
    with silver_manifest_path.open("w", encoding="utf-8") as f:
        json.dump(silver_manifest, f, ensure_ascii=False, indent=2)

    return silver_manifest
