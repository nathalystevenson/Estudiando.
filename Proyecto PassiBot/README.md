---
title: PassiBot
emoji: 🌱
colorFrom: green
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# PassiBot - Asistente Fitopatológico (RAG + Medallón)

PassiBot es un asistente conversacional especializado en fitopatología de pasifloras en Colombia (granadilla, gulupa, maracuyá y curuba), estructurado bajo **arquitectura Medallón (Bronze → Silver → Gold)** e inferencia remota vía API.

## Arquitectura Medallón

1. **Bronze (`src/medallion/bronze.py` → `data/bronze/`)**: Ingesta auditable de PDFs con hash `SHA-256`, validación de texto nativo y deduplicación.
2. **Silver (`src/medallion/silver.py` → `data/silver/`)**: Extracción por página con PyMuPDF (`fitz`), limpieza de texto, detección de tablas y delimitadores `== page N ==`.
3. **Gold (`src/medallion/gold.py` → `data/gold/` y `rag_artifacts/`)**: *Chunking* document-aware (700 palabras, solapamiento 120), embeddings `intfloat/multilingual-e5-base` e índice `FAISS IndexFlatIP`.
4. **API y RAG (`src/api/`, `src/rag/`, `src/llm/`)**: Normalización química (`corregir_pregunta`), delimitadores XML con `escapar_xml`, temperatura `0.0` y contrato Pydantic v2 (`ResolucionFitosanitaria`).

## Estructura del Proyecto

* `app.py` / `index.py`: Entrypoints del servidor web y del CLI Medallón.
* `src/`: Código modular (`config.py`, `medallion/`, `rag/`, `llm/`, `api/`).
* `frontend/`: `index.html`, `style.css`, `script.js`.
* `data/`: Capas persistidas (`bronze/`, `silver/`, `gold/`).
* `tests/`: Suite de pruebas (`test_medallion_and_app.py`).
