import base64
import io
import logging
import os
import re
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from faster_whisper import WhisperModel

try:
    from piper import PiperVoice
except ImportError:  # pragma: no cover
    from piper.voice import PiperVoice

load_dotenv()

logger = logging.getLogger(__name__)

WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

PIPER_VOICE_NAME = os.getenv("PIPER_VOICE", "es_ES-davefx-medium")
TTS_MODELS_DIR = Path(os.getenv("PIPER_MODELS_DIR", "/app/models/tts"))

SUPPORTED_AUDIO_EXTENSIONS = {".webm", ".wav", ".ogg", ".mp3", ".m4a", ".flac"}

_whisper_lock = threading.Lock()
_piper_lock = threading.Lock()
_whisper_model: WhisperModel | None = None
_piper_voice: PiperVoice | None = None


def _clean_text_for_tts(text: str) -> str:
    """Strip residual markdown characters so Piper TTS reads clean prose."""
    cleaned = re.sub(r"[*_`~#]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _build_piper_voice_urls(voice_name: str) -> tuple[str, str]:
    """Build Hugging Face download URLs for a Piper voice ONNX model and config."""
    parts = voice_name.split("-")
    if len(parts) < 3:
        raise ValueError(
            f"Formato de PIPER_VOICE inválido '{voice_name}'. "
            "Se esperaba '<locale>-<speaker>-<quality>', por ejemplo 'es_ES-davefx-medium'."
        )

    locale = parts[0]
    quality = parts[-1]
    speaker = "-".join(parts[1:-1])
    lang = locale.split("_")[0]

    base_url = (
        f"https://huggingface.co/rhasspy/piper-voices/resolve/main/"
        f"{lang}/{locale}/{speaker}/{quality}/{voice_name}"
    )
    return f"{base_url}.onnx", f"{base_url}.onnx.json"


def _download_file(url: str, destination: Path) -> None:
    """Download a file atomically with redirect handling."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")

    logger.info("Descargando recurso Piper desde %s -> %s", url, destination)
    try:
        with httpx.Client(follow_redirects=True, timeout=180.0) as client:
            with client.stream("GET", url) as response:
                response.raise_for_status()
                with tmp_path.open("wb") as file:
                    for chunk in response.iter_bytes(chunk_size=65536):
                        if chunk:
                            file.write(chunk)
        os.replace(tmp_path, destination)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def get_whisper_model() -> WhisperModel:
    """Return the singleton WhisperModel instance, loading it on first access."""
    global _whisper_model
    if _whisper_model is not None:
        return _whisper_model

    with _whisper_lock:
        if _whisper_model is None:
            logger.info(
                "Cargando modelo Whisper '%s' (device=%s, compute_type=%s)...",
                WHISPER_MODEL_NAME,
                WHISPER_DEVICE,
                WHISPER_COMPUTE_TYPE,
            )
            _whisper_model = WhisperModel(
                WHISPER_MODEL_NAME,
                device=WHISPER_DEVICE,
                compute_type=WHISPER_COMPUTE_TYPE,
            )
            logger.info("Modelo Whisper cargado en memoria.")
    return _whisper_model


def ensure_piper_voice() -> PiperVoice:
    """Ensure Piper voice files exist locally (downloading if needed) and load them."""
    global _piper_voice
    if _piper_voice is not None:
        return _piper_voice

    with _piper_lock:
        if _piper_voice is not None:
            return _piper_voice

        TTS_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        onnx_path = TTS_MODELS_DIR / f"{PIPER_VOICE_NAME}.onnx"
        config_path = TTS_MODELS_DIR / f"{PIPER_VOICE_NAME}.onnx.json"

        if not onnx_path.exists() or not config_path.exists():
            onnx_url, config_url = _build_piper_voice_urls(PIPER_VOICE_NAME)
            if not onnx_path.exists():
                _download_file(onnx_url, onnx_path)
            if not config_path.exists():
                _download_file(config_url, config_path)

        logger.info("Cargando voz Piper TTS '%s' desde %s...", PIPER_VOICE_NAME, onnx_path)
        _piper_voice = PiperVoice.load(str(onnx_path), config_path=str(config_path))
        logger.info("Voz Piper TTS cargada en memoria.")
    return _piper_voice


def init_voice_models() -> dict[str, bool]:
    """Initialize both Whisper STT and Piper TTS singletons at startup."""
    status = {"whisper_ready": False, "piper_ready": False}
    try:
        get_whisper_model()
        status["whisper_ready"] = True
    except Exception as exc:
        logger.warning("No se pudo precargar Whisper STT en startup: %s", exc)

    try:
        ensure_piper_voice()
        status["piper_ready"] = True
    except Exception as exc:
        logger.warning("No se pudo precargar Piper TTS en startup: %s", exc)

    return status


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.webm") -> tuple[str, float]:
    """Transcribe audio bytes to Spanish text using faster-whisper and return (text, stt_ms)."""
    if not audio_bytes:
        raise ValueError("El archivo de audio recibido está vacío.")

    model = get_whisper_model()
    suffix = Path(filename or "audio.webm").suffix.lower()
    if suffix not in SUPPORTED_AUDIO_EXTENSIONS:
        suffix = ".webm"

    temp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = temp_file.name

        start = time.perf_counter()
        segments, _ = model.transcribe(
            temp_path,
            language="es",
            beam_size=5,
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
            condition_on_previous_text=False,
            no_speech_threshold=0.6,
            compression_ratio_threshold=2.4,
            initial_prompt=(
                "Soporte técnico de TI, computadora, laptop, VPN, correo Outlook, "
                "contraseña corporativa, impresora, Wi-Fi, pantalla azul, congelado."
            ),
        )
        transcript = " ".join(
            segment.text.strip() for segment in segments if segment.text and segment.text.strip()
        ).strip()
        stt_ms = round((time.perf_counter() - start) * 1000, 2)
        return transcript, stt_ms
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def synthesize_speech(text: str) -> tuple[str, float]:
    """Synthesize Spanish speech WAV in memory using Piper TTS and return (base64_wav, tts_ms)."""
    clean_text = _clean_text_for_tts(text)
    if not clean_text:
        raise ValueError("El texto para sintetizar a voz está vacío.")

    voice: Any = ensure_piper_voice()

    start = time.perf_counter()
    wav_buffer = io.BytesIO()
    with wave.open(wav_buffer, "wb") as wav_file:
        if hasattr(voice, "synthesize_wav"):
            voice.synthesize_wav(clean_text, wav_file)
        else:  # compatibility with older piper-tts 1.2.x
            voice.synthesize(clean_text, wav_file)

    audio_base64 = base64.b64encode(wav_buffer.getvalue()).decode("ascii")
    tts_ms = round((time.perf_counter() - start) * 1000, 2)
    return audio_base64, tts_ms
