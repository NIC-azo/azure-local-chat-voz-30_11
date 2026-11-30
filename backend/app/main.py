import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Any

import httpx
from dotenv import load_dotenv
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from app.chat_service import process_chat_message, reset_session
from app.rag import load_and_index_knowledge_base
from app.voice_service import init_voice_models, synthesize_speech, transcribe_audio

load_dotenv()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="Consulta del usuario")
    session_id: str = Field(default="default", description="Identificador de sesión")


class ResetRequest(BaseModel):
    session_id: str = Field(default="default", description="Identificador de sesión")


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, description="Texto a sintetizar en voz")


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Preload RAG index, Whisper STT, and Piper TTS on application startup."""
    try:
        indexed = await load_and_index_knowledge_base()
        if not indexed:
            logger.warning(
                "No se pudo pre-indexar la base de conocimiento al iniciar; "
                "se reintentará automáticamente en la primera consulta."
            )
    except Exception as exc:
        logger.warning("Error inesperado al pre-indexar en startup: %s", exc)

    try:
        await asyncio.to_thread(init_voice_models)
    except Exception as exc:
        logger.warning("Error inesperado al precargar modelos de voz en startup: %s", exc)

    yield


app = FastAPI(
    title="Asistente Local de Soporte Técnico TI con Voz",
    version="0.3.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health_check() -> dict[str, Any]:
    """Verify backend health and connectivity with the local Ollama service."""
    ollama_connected = False
    models: list[str] = []

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags")
            response.raise_for_status()
            data = response.json()
            ollama_connected = True
            models = [
                model["name"]
                for model in data.get("models", [])
                if isinstance(model, dict) and "name" in model
            ]
    except (httpx.HTTPError, ValueError):
        ollama_connected = False
        models = []

    return {
        "status": "ok",
        "ollama_connected": ollama_connected,
        "models": models,
    }


@app.post("/api/chat")
async def chat_endpoint(payload: ChatRequest) -> dict[str, Any]:
    """Process a user query via local RAG and Ollama LLM."""
    if not payload.message.strip():
        raise HTTPException(status_code=400, detail="El mensaje no puede estar vacío.")

    try:
        return await process_chat_message(
            message=payload.message,
            session_id=payload.session_id,
        )
    except (FileNotFoundError, RuntimeError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.post("/api/chat/reset")
async def chat_reset_endpoint(
    payload: ResetRequest = Body(default_factory=ResetRequest),
) -> dict[str, str]:
    """Clear stored conversation history for the given session_id."""
    session_id = (payload.session_id or "default").strip() or "default"
    reset_session(session_id)
    return {
        "status": "ok",
        "session_id": session_id,
        "message": "Historial de conversación limpiado.",
    }


@app.post("/api/tts")
async def tts_endpoint(payload: TTSRequest) -> dict[str, Any]:
    """Synthesize text into base64-encoded WAV audio using local Piper TTS."""
    if not payload.text.strip():
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío.")

    try:
        audio_base64, tts_ms = await asyncio.to_thread(synthesize_speech, payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Error al sintetizar audio con Piper TTS: {exc}",
        ) from exc

    return {
        "audio_base64": audio_base64,
        "mime_type": "audio/wav",
        "tts_ms": tts_ms,
    }


@app.post("/api/voice-chat")
async def voice_chat_endpoint(
    audio: UploadFile = File(...),
    session_id: str = Form("default"),
) -> dict[str, Any]:
    """Run full offline voice pipeline: STT (Whisper) -> RAG + LLM -> TTS (Piper)."""
    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="El archivo de audio enviado está vacío.")

    try:
        transcript, stt_ms = await asyncio.to_thread(
            transcribe_audio,
            audio_bytes,
            audio.filename or "audio.webm",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Error al transcribir audio con Whisper: {exc}",
        ) from exc

    if not transcript.strip():
        raise HTTPException(
            status_code=400,
            detail="No se detectó voz comprensible en el audio enviado.",
        )

    try:
        chat_result = await process_chat_message(
            message=transcript,
            session_id=session_id,
        )
    except (FileNotFoundError, RuntimeError, httpx.HTTPError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    try:
        audio_base64, tts_ms = await asyncio.to_thread(
            synthesize_speech,
            chat_result["bot_response"],
        )
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Error al sintetizar la respuesta con Piper TTS: {exc}",
        ) from exc

    rag_ms = chat_result["metrics"]["rag_ms"]
    llm_ms = chat_result["metrics"]["llm_ms"]
    total_ms = round(stt_ms + rag_ms + llm_ms + tts_ms, 2)

    return {
        "session_id": chat_result["session_id"],
        "transcript": transcript,
        "bot_response": chat_result["bot_response"],
        "in_domain": chat_result["in_domain"],
        "top_score": chat_result["top_score"],
        "matched_sources": chat_result["matched_sources"],
        "audio_base64": audio_base64,
        "audio_mime_type": "audio/wav",
        "metrics": {
            "stt_ms": stt_ms,
            "rag_ms": rag_ms,
            "llm_ms": llm_ms,
            "tts_ms": tts_ms,
            "total_ms": total_ms,
        },
    }
