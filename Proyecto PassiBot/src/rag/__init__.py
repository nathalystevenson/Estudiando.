"""Módulo de recuperación documental (RAG) sobre la capa Medallion Gold."""

from src.rag.retriever import ChunkRecord, PassiBotRetriever, build_context, citation_for, get_retriever
from src.rag.text_utils import build_xml_prompts, corregir_pregunta, escapar_xml

__all__ = [
    "ChunkRecord",
    "PassiBotRetriever",
    "build_context",
    "build_xml_prompts",
    "citation_for",
    "corregir_pregunta",
    "escapar_xml",
    "get_retriever",
]
