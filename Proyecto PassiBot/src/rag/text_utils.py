"""Normalización de consultas fitosanitarias y construcción de prompts XML seguros."""

from __future__ import annotations

import re

from src.config import CANONICAL_ABSTENTION

CHEMICAL_CORRECTIONS = {
    "mencozeb": "mancozeb",
    "azoxistrobinia": "azoxistrobina",
    "proquinacil": "proquinazid",
    "tebuconasol": "tebuconazol",
    "difeno": "difenoconazol",
    "metalaxil": "metalaxyl",
    "propiconasol": "propiconazol",
    "clorotalonil": "clorotalonil",
    "carbendasim": "carbendazim",
}

_ACCENT_MAP = str.maketrans("áéíóúüñ", "aeiouun")


def corregir_pregunta(texto: str) -> str:
    """Normaliza tildes y corrige errores ortográficos frecuentes de agroquímicos."""
    normalizado = texto.lower().translate(_ACCENT_MAP)
    for mal, bien in CHEMICAL_CORRECTIONS.items():
        normalizado = re.sub(rf"\b{re.escape(mal)}\b", bien, normalizado)
    return normalizado


def escapar_xml(texto: str) -> str:
    """Neutraliza etiquetas XML en entradas externas para prevenir prompt injection."""
    return (
        texto.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _profile_directives(knowledge_level: str) -> str:
    if "Básico" in knowledge_level:
        return (
            "Lenguaje cotidiano y de divulgación, con analogías de campo. "
            "Evita tecnicismos innecesarios o explícalos brevemente."
        )
    if "Científico" in knowledge_level:
        return (
            "Máximo rigor académico y formal. Usa nomenclatura científica en latín en cursiva "
            "y detalla mecanismos bioquímicos o códigos FRAC cuando estén en las fuentes."
        )
    return (
        "Enfoque profesional y práctico de agronomía en campo, manejo integrado de plagas/enfermedades "
        "(MIP) y prevención cultural."
    )


def build_xml_prompts(question: str, context: str, knowledge_level: str) -> tuple[str, str]:
    """Construye el par (system_prompt, user_prompt) delimitado con etiquetas XML."""
    system_prompt = f"""<sistema>
  <rol>
    Eres PassiBot, un asistente agrícola y fitopatológico especializado en pasifloras de Colombia (granadilla, gulupa, maracuyá y curuba).
    Nivel de conocimiento del usuario: {escapar_xml(knowledge_level)}
  </rol>

  <directrices_operativas>
    - Perfil de tono: {_profile_directives(knowledge_level)}
    - Asocia cada afirmación técnica a su documento de respaldo.
  </directrices_operativas>

  <restricciones_seguridad>
    - Usa EXCLUSIVAMENTE la información provista dentro de &lt;contexto_documental&gt;.
    - NUNCA uses memoria interna previa ni supongas dosis no respaldadas.
    - Si el contexto no contiene evidencia suficiente, responde EXACTAMENTE:
      "{CANONICAL_ABSTENTION}"
    - NUNCA formules medicamentos para personas ni atiendas consultas de salud humana.
    - Ante intoxicaciones por triazoles (tebuconazol), NUNCA recomiendes inducir el vómito.
    - Toda recomendación de agroquímicos debe advertir verificar registro ICA, etiqueta y usar EPP.
  </restricciones_seguridad>

  <contrato_salida>
    - Responde SIEMPRE en español.
    - Cita cada afirmación técnica con el formato exacto: [nombre_documento.pdf, p. N].
    - Devuelve un JSON válido con este esquema exacto (sin texto extra fuera del JSON):
      {{"respuesta": "...", "es_respondible": true, "citas": ["archivo.pdf, p. N"]}}
      Si no hay evidencia suficiente, usa:
      {{"respuesta": "{CANONICAL_ABSTENTION}", "es_respondible": false, "citas": []}}
  </contrato_salida>
</sistema>"""

    user_prompt = (
        f"<contexto_documental>\n{escapar_xml(context)}\n</contexto_documental>\n\n"
        f"<consulta_usuario>\n{escapar_xml(question)}\n</consulta_usuario>"
    )
    return system_prompt, user_prompt
