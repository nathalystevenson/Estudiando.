# PassiBot

API de soporte fitopatológico para cultivos de pasifloras en Colombia basada en arquitectura Medallón (`Bronze -> Silver -> Gold`) y RAG.

```text
Proyecto_MIE/
├── README.md
└── Proyecto PassiBot/
    ├── app.py                  # Servidor FastAPI / Uvicorn
    ├── index.py                # CLI del pipeline Medallón
    ├── Dockerfile
    ├── requirements.txt
    ├── requirements-lite.txt
    ├── .env.example
    ├── src/
    │   ├── config.py           # Rutas, variables de entorno y red
    │   ├── medallion/          # Capas Bronze, Silver, Gold y job PySpark/Delta
    │   ├── rag/                # Normalización, prompts XML y FAISS
    │   ├── llm/                # Cliente LLM y contratos Pydantic v2
    │   └── api/                # Endpoints (/ , /health, /chat, /feedback)
    ├── data/                   # Capas Medallón (bronze/, silver/, gold/)
    ├── rag_artifacts/          # Índice FAISS sincronizado
    └── tests/                  # Suite de pruebas
```
