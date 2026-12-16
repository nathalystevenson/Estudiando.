"""Esquemas Pydantic v2 de entrada/salida y contratos de seguridad."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field, model_validator


class ChatRequest(BaseModel):
    question: str
    knowledge_level: str = "Técnico / Profesional"
    top_k: int = 4
    min_score: float = 0.70
    weights: dict[str, float] | None = None
    w_others: float = 1.0


class FeedbackRequest(BaseModel):
    message_text: str
    liked: bool


class ResolucionFitosanitaria(BaseModel):
    """Contrato tipado de salida con validación de consistencia en abstención."""

    respuesta: str = Field(..., min_length=1)
    es_respondible: bool
    citas: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validar_consistencia_abstencion(self) -> "ResolucionFitosanitaria":
        if not self.es_respondible and len(self.citas) > 0:
            raise ValueError(
                "Inconsistencia: Un caso no respondible no puede contener citas documentales."
            )
        return self
