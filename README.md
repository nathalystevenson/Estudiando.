# PassiBot — Asistente Fitopatológico para Pasifloras

Sistema conversacional basado en **RAG (Generación Aumentada por Recuperación)** y **arquitectura Medallón (Bronze → Silver → Gold)** para soporte fitopatológico en cultivos de pasifloras en Colombia (granadilla, gulupa, maracuyá y curuba).

## Estructura

```text
Proyecto_MIE/
├── README.md
└── Proyecto PassiBot/
    ├── app.py                  # Entrypoint FastAPI / Uvicorn
    ├── index.py                # CLI del pipeline Medallón
    ├── src/
    │   ├── config.py           # Rutas, variables de entorno y DNS
    │   ├── medallion/          # Capas Bronze, Silver y Gold
    │   ├── rag/                # Normalización, prompts XML y FAISS
    │   ├── llm/                # Cliente LLM y contratos Pydantic v2
    │   └── api/                # Rutas HTTP (/health, /chat, /feedback)
    ├── frontend/               # Interfaz web (HTML, CSS, JS)
    ├── data/                   # Capas Medallón (bronze/, silver/, gold/)
    ├── rag_artifacts/          # Artefactos FAISS sincronizados
    └── tests/                  # Pruebas unitarias y de integración
```

## Ejecución Rápida

```powershell
cd "Proyecto PassiBot"
& ".\.venv\Scripts\python.exe" tests\test_medallion_and_app.py
& ".\.venv\Scripts\python.exe" app.py
```

Consulta [`Proyecto PassiBot/Cómo Ejecutar.md`](Proyecto%20PassiBot/C%C3%B3mo%20Ejecutar.md) para los detalles de instalación y pipeline.
