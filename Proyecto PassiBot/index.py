"""Punto de entrada CLI para ejecutar el pipeline Medallion (Bronze -> Silver -> Gold)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.medallion.pipeline import run_pipeline

BASE_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pipeline Medallion de PassiBot (Bronze -> Silver -> Gold)."
    )
    parser.add_argument(
        "--stage",
        choices=["bronze", "silver", "gold", "all", "sync-gold"],
        default="all",
        help="Etapa a ejecutar (por defecto: all).",
    )
    parser.add_argument(
        "--copy-raw",
        action="store_true",
        help="Copia físicamente los PDFs originales en data/bronze/raw/.",
    )
    parser.add_argument(
        "--remote-embeddings",
        action="store_true",
        help="Prioriza embeddings remotos (HF Router / Databricks) para ahorrar RAM local.",
    )
    parser.add_argument(
        "--skip-embeddings",
        action="store_true",
        help="Genera chunks Gold sin recalcular el índice vectorial FAISS.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    try:
        run_pipeline(
            base_dir=BASE_DIR,
            stage=args.stage,
            copy_raw=args.copy_raw,
            prefer_remote_embeddings=args.remote_embeddings,
            skip_embeddings=args.skip_embeddings,
        )
    except Exception as exc:
        print(f"ERROR en pipeline Medallion: {exc}", file=sys.stderr)
        sys.exit(1)
