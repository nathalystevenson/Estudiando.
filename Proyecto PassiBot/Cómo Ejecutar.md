## Cómo Ejecutar PassiBot

### 1. Variables de Entorno

Copia `.env.example` a `.env` y completa tus credenciales de API:

```env
DATABRICKS_HOST=https://tu-endpoint-host
DATABRICKS_TOKEN=tu_token
DATABRICKS_MODEL=databricks-meta-llama-3-3-70b-instruct
USE_LOCAL_EMBEDDINGS=false
```

### 2. Instalación

Desde `Proyecto PassiBot/`:

* **Modo ligero (embeddings remotos, sin PyTorch local):**
  ```bash
  pip install -r requirements-lite.txt
  ```
* **Modo completo (incluye PyMuPDF y embeddings locales):**
  ```bash
  pip install -r requirements.txt
  ```

### 3. Pipeline Medallón (`Bronze -> Silver -> Gold`)

```bash
python index.py --stage all
```

Etapas individuales:
```bash
python index.py --stage bronze
python index.py --stage silver
python index.py --stage gold --remote-embeddings
python index.py --stage sync-gold
```

### 4. Pruebas y Servidor

```bash
python tests/test_medallion_and_app.py
python app.py
```

Servidor disponible en `http://localhost:7860` (estado en `/health`).
