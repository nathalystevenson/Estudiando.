"""Configuración centralizada, rutas y utilidades de red para PassiBot."""

from __future__ import annotations

import json
import os
import socket
import ssl
import sys
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
BRONZE_DIR = DATA_DIR / "bronze"
SILVER_DIR = DATA_DIR / "silver"
GOLD_DIR = DATA_DIR / "gold"
LEGACY_ARTIFACT_DIR = BASE_DIR / "rag_artifacts"
def _resolve_source_dir() -> Path:
    custom = (os.getenv("PASSIBOT_SOURCES_DIR") or "").strip()
    if custom:
        return Path(custom)
    local_sources = BASE_DIR / "sources"
    if local_sources.exists() and any(local_sources.glob("*.pdf")):
        return local_sources
    external_sources = BASE_DIR.parent.parent / "PassiBot_PDFs_Individuales"
    if external_sources.exists():
        return external_sources
    return local_sources


SOURCE_DIR = _resolve_source_dir()
FRONTEND_DIR = BASE_DIR / "frontend"
FEEDBACK_FILE = BASE_DIR / "feedback_log.csv"

load_dotenv(dotenv_path=BASE_DIR / ".env")

EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-base")
CANONICAL_ABSTENTION = "No encuentro esa información en la documentación proporcionada."

DATABRICKS_DEFAULT_MODEL = "databricks-meta-llama-3-3-70b-instruct"
DATABRICKS_FALLBACK_MODELS = [
    "databricks-meta-llama-3-3-70b-instruct",
    "databricks-llama-4-maverick",
    "databricks-gemma-3-12b-it",
    "databricks-meta-llama-3-1-8b-instruct",
    "databricks-gpt-oss-20b",
]

_ORIGINAL_GETADDRINFO = socket.getaddrinfo
_DNS_CACHE: dict[str, str] = {}
_DOH_HOSTS = {"api-inference.huggingface.co", "router.huggingface.co"}


def _custom_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if host in _DNS_CACHE:
        return _ORIGINAL_GETADDRINFO(_DNS_CACHE[host], port, family, type, proto, flags)
    try:
        return _ORIGINAL_GETADDRINFO(host, port, family, type, proto, flags)
    except Exception:
        if host in _DOH_HOSTS:
            try:
                url = f"https://8.8.8.8/resolve?name={host}&type=A"
                req = urllib.request.Request(url, headers={"Host": "dns.google"})
                ctx = ssl.create_default_context()
                ctx.check_hostname = False
                ctx.verify_mode = ssl.CERT_NONE
                with urllib.request.urlopen(req, context=ctx, timeout=3) as response:
                    if response.status == 200:
                        data = json.loads(response.read().decode())
                        for ans in data.get("Answer", []):
                            if ans.get("type") == 1:
                                ip = ans["data"]
                                _DNS_CACHE[host] = ip
                                return _ORIGINAL_GETADDRINFO(ip, port, family, type, proto, flags)
            except Exception as doh_err:
                print(f"Fallo Google DoH: {doh_err}", file=sys.stderr)
        raise


def configure_network() -> None:
    """Aplica resolución DNS resiliente según variables de entorno."""
    if os.environ.get("RENDER") == "true":
        def force_ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
            if family == 0:
                family = socket.AF_INET
            return _ORIGINAL_GETADDRINFO(host, port, family, type, proto, flags)

        socket.getaddrinfo = force_ipv4_getaddrinfo
    elif os.environ.get("USE_CUSTOM_DNS") == "true":
        socket.getaddrinfo = _custom_getaddrinfo


def resolve_gold_paths() -> tuple[Path, Path]:
    """Prioriza artefactos de data/gold/ y usa rag_artifacts/ como respaldo."""
    gold_faiss = GOLD_DIR / "sources.faiss"
    gold_chunks = GOLD_DIR / "chunks.json"
    if gold_faiss.exists() and gold_chunks.exists():
        return gold_faiss, gold_chunks
    return LEGACY_ARTIFACT_DIR / "sources.faiss", LEGACY_ARTIFACT_DIR / "chunks.json"
