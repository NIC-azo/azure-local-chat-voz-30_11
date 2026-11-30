export interface HealthResponse {
  status: string;
  ollama_connected: boolean;
  models: string[];
}

export interface MatchedSource {
  id: string;
  categoria: string;
  pregunta: string;
  score: number;
}

export interface TurnMetrics {
  stt_ms?: number;
  rag_ms: number;
  llm_ms: number;
  tts_ms?: number;
  total_ms: number;
}

export interface ChatResponse {
  session_id: string;
  user_message: string;
  bot_response: string;
  in_domain: boolean;
  top_score: number;
  matched_sources: MatchedSource[];
  metrics: TurnMetrics;
  audio_base64?: string;
  audio_mime_type?: string;
}

export interface TTSResponse {
  audio_base64: string;
  mime_type: string;
  tts_ms: number;
}

export interface VoiceChatResponse {
  session_id: string;
  transcript: string;
  bot_response: string;
  in_domain: boolean;
  top_score: number;
  matched_sources: MatchedSource[];
  audio_base64: string;
  audio_mime_type: string;
  metrics: {
    stt_ms: number;
    rag_ms: number;
    llm_ms: number;
    tts_ms: number;
    total_ms: number;
  };
}

export interface ResetResponse {
  status: string;
  session_id: string;
  message: string;
}

export function getApiBaseUrl(): string {
  const hostname = window.location.hostname || "localhost";
  const isLocalhost =
    hostname === "localhost" || hostname === "127.0.0.1" || hostname === "::1";
  const envUrl = import.meta.env.VITE_API_URL?.trim();

  if (envUrl && isLocalhost) {
    return envUrl.replace(/\/+$/, "");
  }

  return `http://${hostname}:8000`;
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let detail = `Error HTTP ${response.status}`;
    try {
      const errorBody = (await response.json()) as { detail?: string };
      if (errorBody.detail) {
        detail = errorBody.detail;
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export async function checkHealth(): Promise<HealthResponse> {
  const response = await fetch(`${getApiBaseUrl()}/health`);
  return parseJsonOrThrow<HealthResponse>(response);
}

export async function synthesizeText(text: string): Promise<TTSResponse> {
  const response = await fetch(`${getApiBaseUrl()}/api/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  return parseJsonOrThrow<TTSResponse>(response);
}

export async function sendTextMessage(
  message: string,
  sessionId: string,
  speakResponse = false,
  onTtsStart?: () => void
): Promise<ChatResponse> {
  const response = await fetch(`${getApiBaseUrl()}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, session_id: sessionId }),
  });
  const chatData = await parseJsonOrThrow<ChatResponse>(response);

  if (!speakResponse) {
    return chatData;
  }

  onTtsStart?.();
  const ttsData = await synthesizeText(chatData.bot_response);
  return {
    ...chatData,
    audio_base64: ttsData.audio_base64,
    audio_mime_type: ttsData.mime_type,
    metrics: {
      ...chatData.metrics,
      tts_ms: ttsData.tts_ms,
      total_ms: Number((chatData.metrics.total_ms + ttsData.tts_ms).toFixed(2)),
    },
  };
}

function getAudioFilename(mimeType: string): string {
  const lower = mimeType.toLowerCase();
  if (lower.includes("ogg")) return "grabacion.ogg";
  if (lower.includes("wav")) return "grabacion.wav";
  if (lower.includes("mp4") || lower.includes("m4a")) return "grabacion.m4a";
  if (lower.includes("mpeg") || lower.includes("mp3")) return "grabacion.mp3";
  return "grabacion.webm";
}

export async function sendVoiceMessage(
  audioBlob: Blob,
  sessionId: string
): Promise<VoiceChatResponse> {
  const formData = new FormData();
  const filename = getAudioFilename(audioBlob.type || "audio/webm");
  formData.append("audio", audioBlob, filename);
  formData.append("session_id", sessionId);

  const response = await fetch(`${getApiBaseUrl()}/api/voice-chat`, {
    method: "POST",
    body: formData,
  });
  return parseJsonOrThrow<VoiceChatResponse>(response);
}

export async function resetSession(sessionId: string): Promise<ResetResponse> {
  const response = await fetch(`${getApiBaseUrl()}/api/chat/reset`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId }),
  });
  return parseJsonOrThrow<ResetResponse>(response);
}
