# PassiBot API

Backend FastAPI para recuperación documental fitopatológica sobre pasifloras con arquitectura Medallón (`Bronze -> Silver -> Gold`).

## Módulos

* `app.py` / `index.py`: Entrypoints del servidor API y del pipeline Medallón.
* `src/config.py`: Resolución de rutas (`data/`, `PassiBot_PDFs_Individuales/`), configuración y red.
* `src/medallion/`: `bronze.py`, `silver.py`, `gold.py`, `pipeline.py`, `databricks_medallion_job.py`.
* `src/rag/`: `text_utils.py`, `retriever.py`.
* `src/llm/`: `schemas.py`, `client.py`.
* `src/api/`: `routes.py` (`GET /`, `GET /health`, `POST /chat`, `POST /feedback`).
* `data/`: Capas persistidas `bronze/`, `silver/` y `gold/`.
* `tests/`: `test_medallion_and_app.py`.
