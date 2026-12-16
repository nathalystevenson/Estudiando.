"""Punto de entrada del servidor web PassiBot (FastAPI + Uvicorn)."""

from __future__ import annotations

import os

from src.api.routes import app

__all__ = ["app"]

if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
