import { useCallback, useEffect, useRef, useState } from "react";
import {
  checkHealth,
  getApiBaseUrl,
  resetSession,
  sendTextMessage,
  sendVoiceMessage,
  synthesizeText,
  type HealthResponse,
  type MatchedSource,
  type TurnMetrics,
} from "./api";
import {
  ActivityIcon,
  AlertIcon,
  BookOpenIcon,
  HeadsetIcon,
  KeyboardIcon,
  MicIcon,
  RefreshIcon,
  SendIcon,
  StopIcon,
  VolumeIcon,
} from "./components/Icons";

type PipelineStage =
  | "Listo para hablar"
  | "Grabando audio... (clic para enviar)"
  | "Transcribiendo (STT)..."
  | "Consultando KB + LLM..."
  | "Sintetizando voz (TTS)...";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  inputMode?: "voice" | "text";
  text: string;
  inDomain?: boolean;
  topScore?: number;
  audioBase64?: string;
  audioMimeType?: string;
}

interface TelemetryState {
  inDomain: boolean;
  topScore: number;
  matchedSources: MatchedSource[];
  metrics: TurnMetrics;
}

const QUICK_SUGGESTIONS = [
  {
    text: "No puedo conectarme a la VPN desde mi casa",
    tag: "Redes/VPN",
  },
  {
    text: "Mi computadora está muy lenta y se congela",
    tag: "Hardware",
  },
  {
    text: "¿Cómo preparo un arroz con pollo?",
    tag: "Prueba fuera de dominio",
  },
];

function createSessionId(): string {
  return `sesion-${Date.now().toString(36)}`;
}

function selectSupportedRecorderMimeType(): string | undefined {
  if (typeof MediaRecorder === "undefined") return undefined;
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  return candidates.find((type) => MediaRecorder.isTypeSupported(type));
}

export default function App() {
  const [sessionId, setSessionId] = useState<string>(() => createSessionId());
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<boolean>(false);

  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [textInput, setTextInput] = useState<string>("");
  const [speakTextResponses, setSpeakTextResponses] = useState<boolean>(true);
  const [pipelineStage, setPipelineStage] =
    useState<PipelineStage>("Listo para hablar");
  const [isRecording, setIsRecording] = useState<boolean>(false);
  const [micWarning, setMicWarning] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [telemetry, setTelemetry] = useState<TelemetryState | null>(null);
  const [playingMessageId, setPlayingMessageId] = useState<string | null>(null);
  const [loadingAudioId, setLoadingAudioId] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const audioChunksRef = useRef<Blob[]>([]);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const messagesEndRef = useRef<HTMLDivElement | null>(null);
  const stageTimersRef = useRef<number[]>([]);

  const isProcessing =
    pipelineStage !== "Listo para hablar" &&
    pipelineStage !== "Grabando audio... (clic para enviar)";

  const clearStageTimers = useCallback(() => {
    stageTimersRef.current.forEach((timerId) => window.clearTimeout(timerId));
    stageTimersRef.current = [];
  }, []);

  const refreshHealth = useCallback(async () => {
    try {
      const data = await checkHealth();
      setHealth(data);
      setHealthError(false);
    } catch {
      setHealth(null);
      setHealthError(true);
    }
  }, []);

  useEffect(() => {
    void refreshHealth();
    const interval = window.setInterval(() => {
      void refreshHealth();
    }, 15000);
    return () => window.clearInterval(interval);
  }, [refreshHealth]);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, pipelineStage]);

  useEffect(() => {
    return () => {
      clearStageTimers();
      audioPlayerRef.current?.pause();
      mediaStreamRef.current?.getTracks().forEach((track) => track.stop());
    };
  }, [clearStageTimers]);

  const stopAudio = useCallback(() => {
    if (audioPlayerRef.current) {
      audioPlayerRef.current.pause();
      audioPlayerRef.current.currentTime = 0;
      audioPlayerRef.current = null;
    }
    setPlayingMessageId(null);
  }, []);

  const playBase64Audio = useCallback(
    (messageId: string, audioBase64: string, mimeType = "audio/wav") => {
      stopAudio();
      const audio = new Audio(`data:${mimeType};base64,${audioBase64}`);
      audioPlayerRef.current = audio;
      setPlayingMessageId(messageId);

      audio.onended = () => {
        setPlayingMessageId(null);
        audioPlayerRef.current = null;
      };
      audio.onerror = () => {
        setPlayingMessageId(null);
        audioPlayerRef.current = null;
      };

      void audio.play().catch(() => {
        setPlayingMessageId(null);
        audioPlayerRef.current = null;
      });
    },
    [stopAudio]
  );

  const handleTogglePlayMessage = useCallback(
    async (msg: ChatMessage) => {
      if (playingMessageId === msg.id) {
        stopAudio();
        return;
      }

      if (msg.audioBase64) {
        playBase64Audio(
          msg.id,
          msg.audioBase64,
          msg.audioMimeType || "audio/wav"
        );
        return;
      }

      setLoadingAudioId(msg.id);
      try {
        const tts = await synthesizeText(msg.text);
        setMessages((prev) =>
          prev.map((item) =>
            item.id === msg.id
              ? {
                  ...item,
                  audioBase64: tts.audio_base64,
                  audioMimeType: tts.mime_type,
                }
              : item
          )
        );
        playBase64Audio(msg.id, tts.audio_base64, tts.mime_type);
      } catch (err) {
        setErrorBanner(
          err instanceof Error
            ? err.message
            : "No se pudo sintetizar el audio de la respuesta."
        );
      } finally {
        setLoadingAudioId(null);
      }
    },
    [playBase64Audio, playingMessageId, stopAudio]
  );

  const handleSendText = useCallback(
    async (overrideText?: string) => {
      const content = (overrideText ?? textInput).trim();
      if (!content || isProcessing || isRecording) return;

      setErrorBanner(null);
      if (!overrideText) {
        setTextInput("");
      }

      const userMsgId = `u-${Date.now()}`;
      setMessages((prev) => [
        ...prev,
        {
          id: userMsgId,
          role: "user",
          inputMode: "text",
          text: content,
        },
      ]);

      setPipelineStage("Consultando KB + LLM...");

      try {
        const data = await sendTextMessage(
          content,
          sessionId,
          speakTextResponses,
          () => setPipelineStage("Sintetizando voz (TTS)...")
        );

        const assistantMsgId = `a-${Date.now()}`;
        setMessages((prev) => [
          ...prev,
          {
            id: assistantMsgId,
            role: "assistant",
            text: data.bot_response,
            inDomain: data.in_domain,
            topScore: data.top_score,
            audioBase64: data.audio_base64,
            audioMimeType: data.audio_mime_type,
          },
        ]);

        setTelemetry({
          inDomain: data.in_domain,
          topScore: data.top_score,
          matchedSources: data.matched_sources,
          metrics: data.metrics,
        });

        if (data.audio_base64) {
          playBase64Audio(
            assistantMsgId,
            data.audio_base64,
            data.audio_mime_type || "audio/wav"
          );
        }
      } catch (err) {
        setErrorBanner(
          err instanceof Error
            ? err.message
            : "Error al procesar la consulta con el servidor."
        );
      } finally {
        setPipelineStage("Listo para hablar");
      }
    },
    [
      isProcessing,
      isRecording,
      playBase64Audio,
      sessionId,
      speakTextResponses,
      textInput,
    ]
  );

  const processRecordedAudio = useCallback(
    async (audioBlob: Blob) => {
      clearStageTimers();
      setErrorBanner(null);
      setPipelineStage("Transcribiendo (STT)...");

      const t1 = window.setTimeout(() => {
        setPipelineStage("Consultando KB + LLM...");
      }, 900);
      const t2 = window.setTimeout(() => {
        setPipelineStage("Sintetizando voz (TTS)...");
      }, 7500);
      stageTimersRef.current = [t1, t2];

      try {
        const data = await sendVoiceMessage(audioBlob, sessionId);
        clearStageTimers();

        const userMsgId = `u-${Date.now()}`;
        const assistantMsgId = `a-${Date.now() + 1}`;

        setMessages((prev) => [
          ...prev,
          {
            id: userMsgId,
            role: "user",
            inputMode: "voice",
            text: data.transcript,
          },
          {
            id: assistantMsgId,
            role: "assistant",
            text: data.bot_response,
            inDomain: data.in_domain,
            topScore: data.top_score,
            audioBase64: data.audio_base64,
            audioMimeType: data.audio_mime_type,
          },
        ]);

        setTelemetry({
          inDomain: data.in_domain,
          topScore: data.top_score,
          matchedSources: data.matched_sources,
          metrics: data.metrics,
        });

        if (data.audio_base64) {
          playBase64Audio(
            assistantMsgId,
            data.audio_base64,
            data.audio_mime_type || "audio/wav"
          );
        }
      } catch (err) {
        clearStageTimers();
        setErrorBanner(
          err instanceof Error
            ? err.message
            : "No se pudo completar la consulta por voz."
        );
      } finally {
        setPipelineStage("Listo para hablar");
      }
    },
    [clearStageTimers, playBase64Audio, sessionId]
  );

  const handleToggleRecording = useCallback(async () => {
    if (isProcessing) return;

    if (isRecording) {
      mediaRecorderRef.current?.stop();
      setIsRecording(false);
      return;
    }

    setErrorBanner(null);
    setMicWarning(null);
    stopAudio();

    if (!window.isSecureContext || !navigator.mediaDevices?.getUserMedia) {
      setMicWarning(
        "Por políticas de seguridad del navegador, el acceso al micrófono requiere usar localhost o HTTPS. Puedes continuar probando desde la caja de texto."
      );
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;

      const mimeType = selectSupportedRecorderMimeType();
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);

      audioChunksRef.current = [];
      recorder.ondataavailable = (event) => {
        if (event.data.size > 0) {
          audioChunksRef.current.push(event.data);
        }
      };

      recorder.onstop = () => {
        const recordedType =
          recorder.mimeType || mimeType || "audio/webm";
        const blob = new Blob(audioChunksRef.current, { type: recordedType });
        stream.getTracks().forEach((track) => track.stop());
        mediaStreamRef.current = null;
        mediaRecorderRef.current = null;

        if (blob.size > 0) {
          void processRecordedAudio(blob);
        } else {
          setPipelineStage("Listo para hablar");
          setErrorBanner("No se capturó audio en la grabación.");
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start();
      setIsRecording(true);
      setPipelineStage("Grabando audio... (clic para enviar)");
    } catch (err) {
      const message =
        err instanceof DOMException && err.name === "NotAllowedError"
          ? "Permiso de micrófono denegado. Habilita el micrófono en tu navegador o usa la caja de texto (en LAN HTTP el navegador requiere localhost o HTTPS)."
          : "No se pudo acceder al micrófono. Verifica que haya un dispositivo conectado o utiliza la entrada de texto.";
      setMicWarning(message);
      setIsRecording(false);
      setPipelineStage("Listo para hablar");
    }
  }, [isProcessing, isRecording, processRecordedAudio, stopAudio]);

  const handleNewSession = useCallback(async () => {
    stopAudio();
    clearStageTimers();
    if (isRecording) {
      mediaRecorderRef.current?.stop();
      setIsRecording(false);
    }

    const oldSessionId = sessionId;
    const nextSessionId = createSessionId();
    setSessionId(nextSessionId);
    setMessages([]);
    setTelemetry(null);
    setErrorBanner(null);
    setPipelineStage("Listo para hablar");

    try {
      await resetSession(oldSessionId);
    } catch {
      // ignore reset errors if backend is temporarily offline
    }
  }, [clearStageTimers, isRecording, sessionId, stopAudio]);

  const backendAndOllamaOk =
    !healthError && health?.status === "ok" && health.ollama_connected;
  const backendOnlyOk =
    !healthError && health?.status === "ok" && !health.ollama_connected;

  const totalMs = telemetry?.metrics.total_ms || 0;
  const latencyRows = telemetry
    ? [
        {
          label: "STT (faster-whisper)",
          ms: telemetry.metrics.stt_ms,
          color: "bg-sky-500",
        },
        {
          label: "RAG (Similitud Coseno)",
          ms: telemetry.metrics.rag_ms,
          color: "bg-emerald-500",
        },
        {
          label: "LLM (Ollama Qwen 2.5)",
          ms: telemetry.metrics.llm_ms,
          color: "bg-violet-500",
        },
        {
          label: "TTS (Piper Local)",
          ms: telemetry.metrics.tts_ms,
          color: "bg-amber-500",
        },
      ]
    : [];

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Header */}
      <header className="border-b border-slate-800/80 bg-slate-900/90 backdrop-blur px-4 sm:px-6 py-3.5">
        <div className="max-w-[1600px] mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-sky-500/15 text-sky-400 ring-1 ring-sky-500/30">
              <HeadsetIcon className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-base sm:text-lg font-bold tracking-tight text-white">
                Mesa de Ayuda TI — Asistente Conversacional Local
              </h1>
              <p className="text-xs text-slate-400">
                API: <span className="font-mono text-slate-300">{getApiBaseUrl()}</span> · Sesión{" "}
                <span className="font-mono text-slate-300">{sessionId}</span>
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Status Pill */}
            <button
              type="button"
              onClick={() => void refreshHealth()}
              title="Actualizar estado de conexión"
              className={`inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-medium ring-1 ring-inset transition cursor-pointer ${
                backendAndOllamaOk
                  ? "bg-emerald-500/10 text-emerald-400 ring-emerald-500/30 hover:bg-emerald-500/15"
                  : backendOnlyOk
                    ? "bg-amber-500/10 text-amber-300 ring-amber-500/30 hover:bg-amber-500/15"
                    : "bg-rose-500/10 text-rose-400 ring-rose-500/30 hover:bg-rose-500/15"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  backendAndOllamaOk
                    ? "bg-emerald-400"
                    : backendOnlyOk
                      ? "bg-amber-400"
                      : "bg-rose-400"
                }`}
              />
              {backendAndOllamaOk
                ? "Backend + Ollama: En línea"
                : backendOnlyOk
                  ? "Backend OK · Ollama desconectado"
                  : "Backend desconectado"}
            </button>

            {/* Active local models */}
            <span className="rounded-md bg-slate-800/90 px-2.5 py-1 text-[11px] font-medium text-sky-300 ring-1 ring-slate-700">
              Whisper small
            </span>
            <span className="rounded-md bg-slate-800/90 px-2.5 py-1 text-[11px] font-medium text-violet-300 ring-1 ring-slate-700">
              Qwen 2.5 3B
            </span>
            <span className="rounded-md bg-slate-800/90 px-2.5 py-1 text-[11px] font-medium text-amber-300 ring-1 ring-slate-700">
              Piper ES
            </span>

            <button
              type="button"
              onClick={() => void handleNewSession()}
              className="inline-flex items-center gap-1.5 rounded-lg bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 ring-1 ring-slate-700 transition hover:bg-slate-700 hover:text-white cursor-pointer"
            >
              <RefreshIcon className="h-3.5 w-3.5" />
              Nueva Sesión
            </button>
          </div>
        </div>
      </header>

      {/* Main 70 / 30 Workspace */}
      <div className="flex-1 max-w-[1600px] w-full mx-auto flex flex-col lg:flex-row gap-4 p-4 sm:p-6 min-h-0">
        {/* Left Column (70%): Conversation + Voice Controls */}
        <section className="lg:w-[70%] flex flex-col rounded-2xl border border-slate-800 bg-slate-900/60 shadow-xl overflow-hidden min-h-[540px] lg:h-[calc(100vh-120px)]">
          {/* Messages Scroll Area */}
          <div className="flex-1 overflow-y-auto p-4 sm:p-6 space-y-4">
            {messages.length === 0 ? (
              <div className="h-full flex flex-col items-center justify-center text-center px-4 py-8">
                <div className="h-14 w-14 rounded-2xl bg-sky-500/10 text-sky-400 ring-1 ring-sky-500/20 flex items-center justify-center mb-4">
                  <MicIcon className="h-7 w-7" />
                </div>
                <h2 className="text-lg font-semibold text-white">
                  Soporte Técnico TI 100% Local por Voz o Texto
                </h2>
                <p className="mt-1.5 max-w-md text-sm text-slate-400">
                  Presiona el micrófono para hacer tu consulta en español o elige una
                  sugerencia rápida para probar el pipeline RAG + LLM + TTS.
                </p>

                <div className="mt-6 flex flex-wrap items-center justify-center gap-2.5 max-w-2xl">
                  {QUICK_SUGGESTIONS.map((item) => (
                    <button
                      key={item.text}
                      type="button"
                      disabled={isProcessing || isRecording}
                      onClick={() => void handleSendText(item.text)}
                      className="group flex flex-col items-start rounded-xl border border-slate-700/80 bg-slate-950/70 px-3.5 py-2.5 text-left transition hover:border-sky-500/50 hover:bg-slate-800/80 disabled:opacity-50 cursor-pointer"
                    >
                      <span className="text-[10px] font-semibold uppercase tracking-wider text-sky-400">
                        {item.tag}
                      </span>
                      <span className="mt-0.5 text-xs text-slate-200 group-hover:text-white">
                        &ldquo;{item.text}&rdquo;
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              messages.map((msg) => {
                const isUser = msg.role === "user";
                const isPlaying = playingMessageId === msg.id;
                const isSynthLoading = loadingAudioId === msg.id;

                return (
                  <div
                    key={msg.id}
                    className={`flex ${isUser ? "justify-end" : "justify-start"}`}
                  >
                    <div
                      className={`max-w-[85%] sm:max-w-[78%] rounded-2xl px-4 py-3 shadow-sm ${
                        isUser
                          ? "bg-sky-600/20 border border-sky-500/30 text-slate-100 rounded-br-sm"
                          : "bg-slate-950/80 border border-slate-800 text-slate-100 rounded-bl-sm"
                      }`}
                    >
                      <div className="mb-1.5 flex flex-wrap items-center gap-2 text-[11px]">
                        <span className="font-semibold text-slate-300">
                          {isUser ? "Usuario" : "Asistente TI"}
                        </span>

                        {isUser && msg.inputMode === "voice" && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-sky-500/15 px-2 py-0.5 text-[10px] font-medium text-sky-300 ring-1 ring-sky-500/30">
                            <MicIcon className="h-3 w-3" />
                            Voz
                          </span>
                        )}

                        {isUser && msg.inputMode === "text" && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-slate-800 px-2 py-0.5 text-[10px] font-medium text-slate-300 ring-1 ring-slate-700">
                            <KeyboardIcon className="h-3 w-3" />
                            Texto
                          </span>
                        )}

                        {!isUser && msg.inDomain !== undefined && (
                          <span
                            className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[10px] font-semibold ring-1 ring-inset ${
                              msg.inDomain
                                ? "bg-emerald-500/10 text-emerald-400 ring-emerald-500/30"
                                : "bg-amber-500/10 text-amber-300 ring-amber-500/30"
                            }`}
                          >
                            {msg.inDomain
                              ? `En dominio TI (Score: ${(msg.topScore ?? 0).toFixed(2)})`
                              : `Fuera de dominio (Score: ${(msg.topScore ?? 0).toFixed(2)})`}
                          </span>
                        )}
                      </div>

                      <p className="text-sm leading-relaxed text-slate-100 whitespace-pre-wrap">
                        {msg.text}
                      </p>

                      {!isUser && (
                        <div className="mt-2.5 flex items-center gap-2 pt-2 border-t border-slate-800/80">
                          <button
                            type="button"
                            disabled={isSynthLoading}
                            onClick={() => void handleTogglePlayMessage(msg)}
                            className={`inline-flex items-center gap-1.5 rounded-lg px-2.5 py-1 text-xs font-medium transition cursor-pointer ${
                              isPlaying
                                ? "bg-rose-500/15 text-rose-300 ring-1 ring-rose-500/30 hover:bg-rose-500/25"
                                : "bg-slate-800 text-slate-200 ring-1 ring-slate-700 hover:bg-slate-700"
                            } disabled:opacity-50`}
                          >
                            {isPlaying ? (
                              <>
                                <StopIcon className="h-3.5 w-3.5" />
                                Detener audio
                              </>
                            ) : (
                              <>
                                <VolumeIcon className="h-3.5 w-3.5" />
                                {isSynthLoading
                                  ? "Generando audio..."
                                  : "Reproducir audio"}
                              </>
                            )}
                          </button>
                        </div>
                      )}
                    </div>
                  </div>
                );
              })
            )}

            {isProcessing && (
              <div className="flex justify-start">
                <div className="inline-flex items-center gap-2.5 rounded-2xl rounded-bl-sm border border-slate-800 bg-slate-950/80 px-4 py-3 text-xs text-sky-300">
                  <span className="h-2.5 w-2.5 rounded-full bg-sky-400 animate-pulse" />
                  {pipelineStage}
                </div>
              </div>
            )}

            <div ref={messagesEndRef} />
          </div>

          {/* Alerts */}
          {(micWarning || errorBanner) && (
            <div className="px-4 sm:px-6 pb-2 space-y-2">
              {micWarning && (
                <div className="flex items-start gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3.5 py-2.5 text-xs text-amber-200">
                  <AlertIcon className="h-4 w-4 shrink-0 text-amber-400 mt-0.5" />
                  <span>{micWarning}</span>
                </div>
              )}
              {errorBanner && (
                <div className="flex items-start justify-between gap-2 rounded-xl border border-rose-500/30 bg-rose-500/10 px-3.5 py-2.5 text-xs text-rose-200">
                  <span>{errorBanner}</span>
                  <button
                    type="button"
                    onClick={() => setErrorBanner(null)}
                    className="text-rose-300 hover:text-white font-semibold cursor-pointer"
                  >
                    Cerrar
                  </button>
                </div>
              )}
            </div>
          )}

          {/* Bottom Controls */}
          <div className="border-t border-slate-800 bg-slate-950/70 p-4 sm:p-5 space-y-3">
            {/* Primary Voice Bar */}
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-3">
                <button
                  type="button"
                  disabled={isProcessing}
                  onClick={() => void handleToggleRecording()}
                  className={`inline-flex items-center gap-2.5 rounded-xl px-4 py-2.5 text-sm font-semibold shadow-lg transition cursor-pointer disabled:opacity-50 disabled:cursor-not-allowed ${
                    isRecording
                      ? "bg-rose-600 text-white hover:bg-rose-500 ring-2 ring-rose-400/50 animate-pulse"
                      : "bg-sky-600 text-white hover:bg-sky-500 ring-1 ring-sky-400/30"
                  }`}
                >
                  {isRecording ? (
                    <>
                      <StopIcon className="h-4 w-4" />
                      Detener y enviar
                    </>
                  ) : (
                    <>
                      <MicIcon className="h-4 w-4" />
                      Hablar
                    </>
                  )}
                </button>

                <div className="flex items-center gap-2 text-xs">
                  <span
                    className={`h-2 w-2 rounded-full ${
                      isRecording
                        ? "bg-rose-500 animate-ping"
                        : isProcessing
                          ? "bg-amber-400 animate-pulse"
                          : "bg-emerald-400"
                    }`}
                  />
                  <span
                    className={`font-medium ${
                      isRecording
                        ? "text-rose-300"
                        : isProcessing
                          ? "text-amber-300"
                          : "text-slate-300"
                    }`}
                  >
                    {pipelineStage}
                  </span>
                </div>
              </div>

              <label className="inline-flex items-center gap-2 text-xs text-slate-300 select-none cursor-pointer">
                <input
                  type="checkbox"
                  checked={speakTextResponses}
                  onChange={(e) => setSpeakTextResponses(e.target.checked)}
                  className="h-4 w-4 rounded border-slate-700 bg-slate-900 text-sky-500 focus:ring-sky-500"
                />
                Leer respuestas de texto en voz alta
              </label>
            </div>

            {/* Text Input Form */}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                void handleSendText();
              }}
              className="flex items-center gap-2"
            >
              <input
                type="text"
                value={textInput}
                onChange={(e) => setTextInput(e.target.value)}
                disabled={isProcessing || isRecording}
                placeholder="Escribe tu consulta de soporte TI (ej. No abre Outlook, olvidé mi clave)..."
                className="flex-1 rounded-xl border border-slate-700 bg-slate-900 px-4 py-2.5 text-sm text-white placeholder-slate-500 focus:border-sky-500 focus:outline-none disabled:opacity-50"
              />
              <button
                type="submit"
                disabled={!textInput.trim() || isProcessing || isRecording}
                className="inline-flex items-center gap-1.5 rounded-xl bg-slate-800 px-4 py-2.5 text-sm font-medium text-white ring-1 ring-slate-700 transition hover:bg-slate-700 disabled:opacity-40 disabled:cursor-not-allowed cursor-pointer"
              >
                <SendIcon className="h-4 w-4" />
                Enviar
              </button>
            </form>
          </div>
        </section>

        {/* Right Column (30%): Telemetry + RAG Sources */}
        <aside className="lg:w-[30%] flex flex-col gap-4 lg:h-[calc(100vh-120px)] lg:overflow-y-auto">
          {/* Latency Breakdown Card */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 sm:p-5 shadow-xl">
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2">
                <ActivityIcon className="h-4 w-4 text-sky-400" />
                <h2 className="text-sm font-semibold text-white">
                  Desglose de Latencia (último turno)
                </h2>
              </div>
              {telemetry && (
                <span className="rounded-md bg-slate-800 px-2 py-0.5 text-xs font-mono text-slate-200">
                  {telemetry.metrics.total_ms.toFixed(1)} ms
                </span>
              )}
            </div>

            {telemetry ? (
              <div className="space-y-3">
                {latencyRows.map((row) => {
                  const hasValue = row.ms !== undefined;
                  const pct =
                    hasValue && totalMs > 0
                      ? Math.min(100, Math.max(2, ((row.ms ?? 0) / totalMs) * 100))
                      : 0;

                  return (
                    <div key={row.label} className="space-y-1">
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-slate-300">{row.label}</span>
                        <span className="font-mono text-slate-200">
                          {hasValue ? `${row.ms!.toFixed(1)} ms` : "—"}
                        </span>
                      </div>
                      <div className="h-2 w-full rounded-full bg-slate-800 overflow-hidden">
                        <div
                          className={`h-full rounded-full transition-all duration-500 ${row.color}`}
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}

                <div className="pt-3 mt-3 border-t border-slate-800 flex items-center justify-between text-xs">
                  <span className="font-semibold text-slate-200">
                    Tiempo Total
                  </span>
                  <span className="font-mono font-bold text-sky-400">
                    {telemetry.metrics.total_ms.toFixed(1)} ms
                  </span>
                </div>
              </div>
            ) : (
              <p className="text-xs text-slate-500">
                Envía una consulta por voz o texto para visualizar los tiempos de
                ejecución local en CPU.
              </p>
            )}
          </div>

          {/* Retrieved KB Sources Card */}
          <div className="flex-1 rounded-2xl border border-slate-800 bg-slate-900/60 p-4 sm:p-5 shadow-xl">
            <div className="flex items-center justify-between mb-4">
              <div className="flex items-center gap-2">
                <BookOpenIcon className="h-4 w-4 text-emerald-400" />
                <h2 className="text-sm font-semibold text-white">
                  Fuentes Recuperadas (kb.json)
                </h2>
              </div>
              {telemetry && (
                <span className="text-[11px] font-mono text-slate-400">
                  Max: {(telemetry.topScore * 100).toFixed(1)}%
                </span>
              )}
            </div>

            {!telemetry ? (
              <p className="text-xs text-slate-500">
                Aquí se mostrarán los artículos de soporte técnico recuperados por
                similitud coseno (umbral 0.65).
              </p>
            ) : telemetry.matchedSources.length === 0 ? (
              <div className="rounded-xl border border-amber-500/25 bg-amber-500/10 p-3.5 text-xs text-amber-200">
                Ningún artículo de la base de conocimiento superó el umbral de
                similitud <span className="font-mono font-semibold">0.65</span>{" "}
                (máximo obtenido:{" "}
                <span className="font-mono font-semibold">
                  {telemetry.topScore.toFixed(2)}
                </span>
                ).
              </div>
            ) : (
              <div className="space-y-3">
                {telemetry.matchedSources.map((source) => (
                  <article
                    key={source.id}
                    className="rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex items-center gap-1.5">
                        <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[11px] font-mono font-semibold text-emerald-400 ring-1 ring-emerald-500/30">
                          {source.id}
                        </span>
                        <span className="text-[11px] font-medium text-sky-300">
                          {source.categoria}
                        </span>
                      </div>
                      <span className="font-mono text-xs font-semibold text-emerald-400">
                        {(source.score * 100).toFixed(1)}%
                      </span>
                    </div>
                    <p className="text-xs text-slate-200 leading-relaxed">
                      {source.pregunta}
                    </p>
                  </article>
                ))}
              </div>
            )}
          </div>
        </aside>
      </div>
    </div>
  );
}
