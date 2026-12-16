"""Cliente LLM con prioridad en modelos de acceso libre en Databricks y validación Reflexion."""

from __future__ import annotations

import json
import os
import re
import sys

import requests
from pydantic import ValidationError

from src.config import (
    CANONICAL_ABSTENTION,
    DATABRICKS_DEFAULT_MODEL,
    DATABRICKS_FALLBACK_MODELS,
)
from src.llm.schemas import ResolucionFitosanitaria
from src.rag.text_utils import build_xml_prompts

try:
    from huggingface_hub import InferenceClient
except ImportError:  # pragma: no cover
    InferenceClient = None


def _normalize_databricks_host(raw_host: str) -> str:
    host = raw_host.strip().rstrip("/")
    if host and not host.startswith("http"):
        host = f"https://{host}"
    return host


def get_active_provider_info() -> tuple[str, str]:
    """Devuelve (proveedor, modelo) activo según las credenciales configuradas."""
    has_databricks = bool(
        (os.getenv("DATABRICKS_HOST") or "").strip()
        and (os.getenv("DATABRICKS_TOKEN") or "").strip()
    )
    if has_databricks:
        return "databricks", (os.getenv("DATABRICKS_MODEL") or DATABRICKS_DEFAULT_MODEL).strip()
    if (os.getenv("GEMINI_API_KEY") or "").strip():
        return "gemini", "gemini-2.0-flash"
    if (os.getenv("GROQ_API_KEY") or "").strip():
        return "groq", "llama-3.3-70b-versatile"
    return "huggingface", "Qwen/Qwen2.5-7B-Instruct"


def call_databricks_llm(messages: list[dict[str, str]]) -> str | None:
    """Consulta Foundation Model APIs de acceso libre en Databricks (0 consumo local)."""
    raw_host = (os.getenv("DATABRICKS_HOST") or "").strip()
    token = (os.getenv("DATABRICKS_TOKEN") or "").strip()
    if not raw_host or not token:
        return None

    host = _normalize_databricks_host(raw_host)
    preferred = (os.getenv("DATABRICKS_MODEL") or DATABRICKS_DEFAULT_MODEL).strip()
    models = [preferred] + [m for m in DATABRICKS_FALLBACK_MODELS if m != preferred]
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}

    last_error = ""
    for model in models:
        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "top_p": 1.0,
            "max_tokens": 700,
        }
        unified_url = f"{host}/serving-endpoints/chat/completions"
        try:
            res = requests.post(unified_url, headers=headers, json=payload, timeout=25)
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"].strip()
            if res.status_code == 404:
                inv_url = f"{host}/serving-endpoints/{model}/invocations"
                inv_payload = {k: v for k, v in payload.items() if k != "model"}
                res_inv = requests.post(inv_url, headers=headers, json=inv_payload, timeout=25)
                if res_inv.status_code == 200:
                    return res_inv.json()["choices"][0]["message"]["content"].strip()
                last_error = f"{model}: HTTP {res_inv.status_code} {res_inv.text[:200]}"
            else:
                last_error = f"{model}: HTTP {res.status_code} {res.text[:200]}"
        except Exception as exc:
            last_error = f"{model}: {exc}"

    print(f"Advertencia Databricks LLM: {last_error}", file=sys.stderr)
    return None


def _call_fallback_llms(messages: list[dict[str, str]]) -> str:
    """Proveedores de respaldo si Databricks no está configurado o falla."""
    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
    hf_token = (os.getenv("HF_TOKEN") or "").strip()

    system_text = messages[0]["content"]
    user_text = "\n\n".join(m["content"] for m in messages[1:])

    if gemini_key:
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
            payload = {
                "contents": [{"parts": [{"text": f"{system_text}\n\n{user_text}"}]}],
                "generationConfig": {"temperature": 0.0, "topP": 1.0, "maxOutputTokens": 700},
            }
            res = requests.post(url, json=payload, timeout=20)
            if res.status_code == 200:
                return res.json()["candidates"][0]["content"]["parts"][0]["text"].strip()
        except Exception as exc:
            print(f"Error al consultar Gemini API: {exc}", file=sys.stderr)

    if groq_key:
        try:
            url = "https://api.groq.com/openai/v1/chat/completions"
            headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
            payload = {
                "model": "llama-3.3-70b-versatile",
                "messages": messages,
                "temperature": 0.0,
                "top_p": 1.0,
                "max_tokens": 700,
            }
            res = requests.post(url, json=payload, headers=headers, timeout=20)
            if res.status_code == 200:
                return res.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            print(f"Error al consultar Groq API: {exc}", file=sys.stderr)

    if hf_token and InferenceClient is not None:
        client = InferenceClient(api_key=hf_token)
        hf_models = [
            "Qwen/Qwen2.5-7B-Instruct",
            "meta-llama/Llama-3.1-8B-Instruct",
            "google/gemma-2-9b-it",
        ]
        last_error = ""
        for model in hf_models:
            try:
                response = client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=700,
                    temperature=0.0,
                    top_p=1.0,
                )
                ans = response.choices[0].message.content or ""
                return re.sub(r"<think>.*?</think>", "", ans, flags=re.DOTALL | re.IGNORECASE).strip()
            except Exception as exc:
                last_error = str(exc)
        if "402" in last_error or "Payment Required" in last_error or "credits" in last_error.lower():
            return (
                "⚠️ **Créditos de Hugging Face agotados.** Configura `DATABRICKS_HOST` y `DATABRICKS_TOKEN` "
                "en `.env` para usar los modelos de acceso libre en Databricks sin consumir recursos locales."
            )
        return f"Error al consultar el modelo de respaldo: {last_error}"

    return (
        "Error de configuración: configura `DATABRICKS_HOST` y `DATABRICKS_TOKEN` en `.env` "
        "(o una clave de respaldo como `GEMINI_API_KEY` / `GROQ_API_KEY`)."
    )


def call_active_llm(messages: list[dict[str, str]]) -> str:
    """Prioriza Databricks Foundation Models y cae a proveedores de respaldo."""
    databricks_ans = call_databricks_llm(messages)
    if databricks_ans is not None:
        return databricks_ans
    return _call_fallback_llms(messages)


def parse_contract_output(raw_text: str) -> ResolucionFitosanitaria:
    """Valida la salida con Pydantic v2 o construye un contrato seguro desde texto plano."""
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text.strip(), flags=re.IGNORECASE)
    json_match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if json_match and '"respuesta"' in json_match.group(0):
        data = json.loads(json_match.group(0))
        return ResolucionFitosanitaria(**data)

    is_abstention = (
        CANONICAL_ABSTENTION.lower() in raw_text.lower()
        or "no encontre informacion suficiente" in raw_text.lower()
        or "no encontré información suficiente" in raw_text.lower()
    )
    if is_abstention:
        return ResolucionFitosanitaria(
            respuesta=CANONICAL_ABSTENTION,
            es_respondible=False,
            citas=[],
        )

    citas = re.findall(r"\[([a-zA-Z0-9_\-\s\.]+\.pdf,\s*pp?\.\s*\d+(?:\-\d+)?)\]", raw_text)
    return ResolucionFitosanitaria(
        respuesta=raw_text.strip(),
        es_respondible=True,
        citas=citas,
    )


def generate_answer(question: str, context: str, knowledge_level: str) -> ResolucionFitosanitaria:
    """Genera respuesta determinista (T=0.0) con validación Pydantic v2 y bucle Reflexion."""
    system_prompt, user_prompt = build_xml_prompts(question, context, knowledge_level)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    raw_output = call_active_llm(messages)
    try:
        return parse_contract_output(raw_output)
    except (ValidationError, json.JSONDecodeError) as err:
        correction_messages = messages + [
            {"role": "assistant", "content": raw_output},
            {
                "role": "user",
                "content": (
                    f"Tu respuesta violó el contrato Pydantic ({err}). "
                    "Corrige el JSON respetando: si es_respondible=false entonces citas=[]."
                ),
            },
        ]
        retry_output = call_active_llm(correction_messages)
        try:
            return parse_contract_output(retry_output)
        except Exception:
            return ResolucionFitosanitaria(
                respuesta=CANONICAL_ABSTENTION,
                es_respondible=False,
                citas=[],
            )
