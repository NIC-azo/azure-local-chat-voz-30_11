import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://ollama:11434").rstrip("/")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
RAG_SIMILARITY_THRESHOLD = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.55"))

DEFAULT_KB_CANDIDATES = [
    Path(__file__).resolve().parents[1] / "knowledge_base" / "kb.json",
    Path(__file__).resolve().parents[2] / "knowledge_base" / "kb.json",
    Path.cwd() / "knowledge_base" / "kb.json",
]


def _resolve_kb_path() -> Path:
    env_path = os.getenv("KB_PATH")
    if env_path:
        return Path(env_path)
    for candidate in DEFAULT_KB_CANDIDATES:
        if candidate.exists():
            return candidate
    return DEFAULT_KB_CANDIDATES[0]


KB_PATH = _resolve_kb_path()

_index_lock = asyncio.Lock()
_kb_entries: list[dict[str, Any]] = []
_kb_vectors: np.ndarray | None = None
_kb_mtime: float | None = None


async def _fetch_embedding(
    client: httpx.AsyncClient,
    text: str,
    max_retries: int = 3,
    retry_delay: float = 1.5,
) -> np.ndarray:
    """Request an embedding vector from Ollama with retries while Ollama is loading."""
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/embeddings",
                json={"model": EMBEDDING_MODEL, "prompt": text},
            )
            if response.status_code == 404:
                raise RuntimeError(
                    f"Modelo '{EMBEDDING_MODEL}' no encontrado en Ollama. "
                    f"Ejecuta: docker compose exec ollama ollama pull {EMBEDDING_MODEL}"
                )
            response.raise_for_status()
            payload = response.json()
            embedding = payload.get("embedding")
            if not isinstance(embedding, list) or not embedding:
                raise ValueError("Respuesta de embedding vacía o inválida desde Ollama")
            return np.asarray(embedding, dtype=np.float32)
        except (httpx.HTTPError, ValueError) as exc:
            last_error = exc
            if attempt < max_retries:
                await asyncio.sleep(retry_delay)

    raise RuntimeError(
        f"No se pudo obtener embedding desde Ollama ({OLLAMA_BASE_URL}): {last_error}"
    )


def _read_kb_file() -> tuple[list[dict[str, Any]], float]:
    """Read kb.json from disk and return its entries along with file mtime."""
    if not KB_PATH.exists():
        raise FileNotFoundError(f"Archivo de base de conocimiento no encontrado: {KB_PATH}")
    mtime = KB_PATH.stat().st_mtime
    with KB_PATH.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, list):
        raise ValueError("knowledge_base/kb.json debe contener una lista de artículos")
    return data, mtime


async def load_and_index_knowledge_base(
    max_retries: int = 5,
    retry_delay: float = 3.0,
) -> bool:
    """Load kb.json and build in-memory embeddings via Ollama, retrying if Ollama is starting."""
    global _kb_entries, _kb_vectors, _kb_mtime

    async with _index_lock:
        entries, mtime = _read_kb_file()
        if not entries:
            _kb_entries = []
            _kb_vectors = np.empty((0, 0), dtype=np.float32)
            _kb_mtime = mtime
            return True

        for attempt in range(1, max_retries + 1):
            try:
                vectors: list[np.ndarray] = []
                async with httpx.AsyncClient(timeout=30.0) as client:
                    for entry in entries:
                        text = f"{entry.get('pregunta', '')} {entry.get('respuesta', '')}".strip()
                        vec = await _fetch_embedding(client, text, max_retries=2, retry_delay=1.0)
                        vectors.append(vec)

                _kb_entries = entries
                _kb_vectors = np.vstack(vectors)
                _kb_mtime = mtime
                logger.info(
                    "Base de conocimiento indexada en memoria: %d artículos (modelo %s)",
                    len(_kb_entries),
                    EMBEDDING_MODEL,
                )
                return True
            except RuntimeError as exc:
                logger.warning("Indexación omitida: %s", exc)
                if "no encontrado en Ollama" in str(exc):
                    return False
                if attempt < max_retries:
                    await asyncio.sleep(retry_delay)
            except Exception as exc:
                logger.warning(
                    "Intento %d/%d fallido al indexar la base de conocimiento: %s",
                    attempt,
                    max_retries,
                    exc,
                )
                if attempt < max_retries:
                    await asyncio.sleep(retry_delay)

        return False


async def ensure_index_loaded() -> None:
    """Ensure the in-memory index is loaded and refreshes if kb.json changed on disk."""
    if not KB_PATH.exists():
        raise FileNotFoundError(f"Archivo de base de conocimiento no encontrado: {KB_PATH}")

    current_mtime = KB_PATH.stat().st_mtime
    if _kb_vectors is not None and _kb_mtime == current_mtime:
        return

    loaded = await load_and_index_knowledge_base(max_retries=2, retry_delay=1.5)
    if not loaded or _kb_vectors is None:
        raise RuntimeError(
            "No fue posible indexar la base de conocimiento con Ollama. "
            f"Verifica que Ollama esté activo y el modelo '{EMBEDDING_MODEL}' descargado."
        )


async def search_knowledge_base(query: str, top_k: int = 3) -> dict[str, Any]:
    """Search kb.json using cosine similarity against Ollama embeddings."""
    start = time.perf_counter()
    await ensure_index_loaded()

    if _kb_vectors is None or len(_kb_entries) == 0:
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
        return {"matches": [], "top_score": 0.0, "rag_ms": elapsed_ms}

    async with httpx.AsyncClient(timeout=30.0) as client:
        query_vec = await _fetch_embedding(client, query)

    query_norm = float(np.linalg.norm(query_vec))
    entry_norms = np.linalg.norm(_kb_vectors, axis=1)
    denom = entry_norms * query_norm
    scores = np.where(denom > 0, (_kb_vectors @ query_vec) / denom, 0.0)

    sorted_indices = np.argsort(scores)[::-1]
    top_score = float(scores[sorted_indices[0]]) if len(sorted_indices) > 0 else 0.0

    matches: list[dict[str, Any]] = []
    for idx in sorted_indices:
        score = float(scores[idx])
        if score < RAG_SIMILARITY_THRESHOLD:
            break
        entry = _kb_entries[int(idx)]
        matches.append(
            {
                "id": entry.get("id", ""),
                "categoria": entry.get("categoria", ""),
                "pregunta": entry.get("pregunta", ""),
                "respuesta": entry.get("respuesta", ""),
                "score": round(score, 4),
            }
        )
        if len(matches) >= top_k:
            break

    elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
    return {
        "matches": matches,
        "top_score": round(top_score, 4),
        "rag_ms": elapsed_ms,
    }
