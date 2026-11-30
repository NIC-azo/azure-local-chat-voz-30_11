import os
import re
import time
from typing import Any

import httpx
from dotenv import load_dotenv

from app.rag import search_knowledge_base

load_dotenv()

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")
LLM_MODEL = os.getenv("LLM_MODEL", "qwen2.5:3b")

MAX_HISTORY_MESSAGES = 6
SESSIONS: dict[str, list[dict[str, str]]] = {}

OUT_OF_DOMAIN_RESPONSE = (
    "Lo siento, mi base de conocimiento está limitada exclusivamente a soporte técnico de TI "
    "y no tengo información sobre esa consulta. ¿Puedo ayudarte con algún problema de red, "
    "equipos, cuentas o software?"
)

SYSTEM_PROMPT = (
    "Eres un Asistente Local de Soporte Técnico TI de Mesa de Ayuda.\n"
    "Reglas obligatorias:\n"
    "1. Responde siempre en español con lenguaje cotidiano, sencillo y sin tecnicismos "
    "(evita palabras técnicas innecesarias o explicaciones largas).\n"
    "2. Sé preciso y breve: máximo 2 a 3 oraciones claras y directas, sin listas, viñetas ni asteriscos, "
    "ya que tu respuesta será leída en voz alta.\n"
    "3. Usa ÚNICAMENTE los pasos escritos en el 'Contexto de soporte TI' proporcionado abajo. "
    "Está prohibido inventar teclas (como F8), comandos, causas o pasos que no estén literalmente en ese contexto.\n"
    "4. Solo si la consulta trata de un tema ajeno a soporte técnico de TI o el contexto no sirve para responder, "
    f"responde exactamente:\n{OUT_OF_DOMAIN_RESPONSE}"
)


def _clean_for_tts(text: str) -> str:
    """Remove stray markdown tokens so responses sound natural when read aloud by TTS."""
    cleaned = re.sub(r"[*_`~]", "", text)
    cleaned = re.sub(r"^\s*#+\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _build_context_block(matches: list[dict[str, Any]]) -> str:
    """Format retrieved KB matches as plain-text context for the system prompt."""
    sections = []
    for item in matches:
        sections.append(
            f"[{item['id']} | {item['categoria']}] "
            f"Pregunta: {item['pregunta']} "
            f"Solución: {item['respuesta']}"
        )
    return "\n".join(sections)


def reset_session(session_id: str) -> None:
    """Clear stored conversation history for the given session_id."""
    SESSIONS.pop(session_id, None)


async def process_chat_message(message: str, session_id: str = "default") -> dict[str, Any]:
    """Run RAG lookup, query Ollama LLM when in-domain, and update session memory."""
    total_start = time.perf_counter()
    clean_message = message.strip()
    clean_session = (session_id or "default").strip() or "default"

    rag_result = await search_knowledge_base(clean_message, top_k=3)
    matches = rag_result["matches"]
    top_score = rag_result["top_score"]
    rag_ms = rag_result["rag_ms"]

    if not matches:
        total_ms = round((time.perf_counter() - total_start) * 1000, 2)
        return {
            "session_id": clean_session,
            "user_message": clean_message,
            "bot_response": OUT_OF_DOMAIN_RESPONSE,
            "in_domain": False,
            "top_score": top_score,
            "matched_sources": [],
            "metrics": {
                "rag_ms": rag_ms,
                "llm_ms": 0.0,
                "total_ms": total_ms,
            },
        }

    history = SESSIONS.get(clean_session, [])[-MAX_HISTORY_MESSAGES:]
    context_block = _build_context_block(matches)

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": (
                f"{SYSTEM_PROMPT}\n\n"
                f"Contexto de soporte TI para la consulta actual:\n{context_block}"
            ),
        },
        *history,
        {"role": "user", "content": clean_message},
    ]

    llm_start = time.perf_counter()
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json={
                "model": LLM_MODEL,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 160},
            },
        )
        response.raise_for_status()
        payload = response.json()

    llm_ms = round((time.perf_counter() - llm_start) * 1000, 2)

    raw_reply = payload.get("message", {}).get("content", "")
    bot_response = _clean_for_tts(raw_reply) or OUT_OF_DOMAIN_RESPONSE
    lower_reply = bot_response.lower()
    is_refusal = (
        lower_reply.startswith("lo siento, mi base de conocimiento está limitada")
        or lower_reply.startswith("lo siento, no entiendo")
        or lower_reply.startswith("lo siento, no tengo información")
    )

    if is_refusal:
        total_ms = round(rag_ms + llm_ms, 2)
        return {
            "session_id": clean_session,
            "user_message": clean_message,
            "bot_response": OUT_OF_DOMAIN_RESPONSE,
            "in_domain": False,
            "top_score": top_score,
            "matched_sources": [],
            "metrics": {
                "rag_ms": rag_ms,
                "llm_ms": llm_ms,
                "total_ms": total_ms,
            },
        }

    updated_history = [
        *history,
        {"role": "user", "content": clean_message},
        {"role": "assistant", "content": bot_response},
    ][-MAX_HISTORY_MESSAGES:]
    SESSIONS[clean_session] = updated_history

    matched_sources = [
        {
            "id": item["id"],
            "categoria": item["categoria"],
            "pregunta": item["pregunta"],
            "score": item["score"],
        }
        for item in matches
    ]

    total_ms = round(rag_ms + llm_ms, 2)
    return {
        "session_id": clean_session,
        "user_message": clean_message,
        "bot_response": bot_response,
        "in_domain": True,
        "top_score": top_score,
        "matched_sources": matched_sources,
        "metrics": {
            "rag_ms": rag_ms,
            "llm_ms": llm_ms,
            "total_ms": total_ms,
        },
    }
