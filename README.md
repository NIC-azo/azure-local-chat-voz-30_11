# Mesa de Ayuda TI — Asistente Conversacional Local con Voz (100 % Offline / CPU)

Asistente conversacional de soporte técnico TI ejecutado íntegramente en local mediante contenedores Docker, sin dependencia de servicios en la nube ni GPU dedicada. Integra reconocimiento de voz (**STT**), recuperación aumentada (**RAG**), modelo de lenguaje (**LLM**) y síntesis de voz (**TTS**) en español.

---

## 1. Descripción General y Arquitectura Elegida

El sistema implementa una arquitectura desacoplada en tres servicios dentro de una red bridge aislada (`ti_assistant_net`):

```mermaid
flowchart TD
    User["Usuario (Micrófono / Texto en Navegador)"] -->|"HTTP :5173"| FE["Frontend React + Vite + Tailwind (pnpm)"]
    FE -->|"REST / Multipart :8000"| BE["Backend FastAPI (Python 3.11)"]

    subgraph DockerNetwork["Red Interna Docker: ti_assistant_net"]
        BE -->|"1. Audio WAV/WebM"| STT["faster-whisper small (INT8 CPU)"]
        STT -->|"Texto transcrito ES"| RAG["RAG Local (NumPy Similitud Coseno >= 0.65)"]
        KB[("knowledge_base/kb.json (28 artículos)")] -->|"Carga en startup"| RAG
        RAG -->|"POST /api/embeddings :11434"| OLLAMA["Ollama (nomic-embed-text + qwen2.5:3b)"]
        RAG -->|"Contexto filtrado + Historial (6 turnos)"| LLM["Chat Service + System Prompt estricto"]
        LLM -->|"POST /api/chat :11434"| OLLAMA
        LLM -->|"Respuesta limpia sin Markdown"| TTS["Piper TTS (es_ES-davefx-medium ONNX)"]
        TTS -->|"WAV en memoria Base64"| BE
    end

    BE -->|"JSON + audio_base64 + telemetría ms"| FE
    FE -->|"Reproducción automática Audio WAV"| User
```

### Comparativa Tecnológica: Alternativas Evaluadas vs. Stack Elegido y Equivalente Azure

| Capa | Alternativas Evaluadas | Elección Final en el Proyecto | Motivo Técnico de Elección | Equivalente en Azure |
| :--- | :--- | :--- | :--- | :--- |
| **STT (Voz a Texto)** | OpenAI Whisper original, Vosk, `faster-whisper` | **`faster-whisper` (`small`, `int8`, CPU)** con `initial_prompt` TI | Hasta 4x más rápido y menor RAM que Whisper original gracias a CTranslate2 en `INT8`, y mayor precisión en español técnico que Vosk. | **Azure Speech-to-Text** |
| **Base de Conocimiento / RAG** | ChromaDB, FAISS, JSON + NumPy | **`knowledge_base/kb.json` (28 artículos) + `nomic-embed-text` + NumPy** (`umbral 0.65`) | Cero sobrecarga de bases vectoriales externas para un catálogo acotado; cálculo matricial exacto en `< 40 ms` y recarga automática por `mtime`. | **Azure AI Search / QnA Maker** |
| **LLM Local** | Llama 3.2 3B, Mistral 7B, LM Studio, `Ollama + qwen2.5:3b` | **`Ollama` + `qwen2.5:3b` (`Q4_K_M`)** con memoria de 6 mensajes y `SYSTEM_PROMPT` estricto | Excelente seguimiento de instrucciones en español, bajo consumo de RAM (`~2.1 GB`) y latencia viable en CPU sin GPU. | **Azure OpenAI Service / Azure Bot Service** |
| **TTS (Texto a Voz)** | Coqui TTS, XTTS v2, pyttsx3, `Piper TTS` | **`Piper TTS` (`es_ES-davefx-medium` ONNX)** | Síntesis neuronal natural en español en `130–300 ms` en CPU, sin latencia ni peso de XTTS y con voz mucho más natural que pyttsx3. | **Azure Text-to-Speech** |
| **Infraestructura** | Ejecución directa en host vs. contenedores | **Docker Compose (`ti_assistant_net`) + volúmenes persistentes + `develop.watch`** | Aislamiento reproducible, persistencia de modelos (`ollama_data`, `whisper_cache`, `tts_models`) y sincronización en vivo de código y KB. | **Azure Container Apps / App Service** |

---

## 2. Dominio, Base de Conocimiento y Ejemplos de Consultas

### Dominio: Mesa de Ayuda de Soporte Técnico TI Corporativo

La base de conocimiento ([knowledge_base/kb.json](knowledge_base/kb.json)) contiene **28 artículos** redactados en lenguaje cotidiano, directo y libre de tecnicismos innecesarios (optimizados para lectura por voz TTS), organizados en 6 categorías:

- **Redes/VPN** (`TI-01` a `TI-05`): fallas de VPN en casa, Wi-Fi sin internet, lentitud en videollamadas, carpetas compartidas y cable de red.
- **Hardware** (`TI-06` a `TI-09`, `TI-26`, `TI-27`): equipo lento o congelado, monitor externo sin imagen, audio/micrófono, batería/cargador, equipo que se apaga de repente y pantalla negra.
- **Software/Office** (`TI-10` a `TI-13`): Outlook sin envío/recepción, activación de licencia Office, fallas en Teams y solicitud de software nuevo.
- **Cuentas/Accesos** (`TI-14` a `TI-17`, `TI-28`): olvido o bloqueo de clave, cambio de teléfono para MFA, permisos a buzones/SharePoint, cambio de contraseña y escalamiento a soporte humano.
- **Impresoras** (`TI-18` a `TI-21`): cola de impresión atascada, instalación por piso/oficina, atasco de papel/tóner y escaneo a correo.
- **Seguridad** (`TI-22` a `TI-25`): reporte de phishing, alertas de antivirus, clave de recuperación BitLocker y restricción de memorias USB.

### Control de Dominio por Umbral RAG (`RAG_SIMILARITY_THRESHOLD=0.65`)

Antes de invocar al LLM, [backend/app/rag.py](backend/app/rag.py) genera el embedding de la consulta mediante `nomic-embed-text` y calcula la similitud coseno contra los 28 artículos vectorizados en memoria:

- Si **ningún artículo supera `0.65`**, [backend/app/chat_service.py](backend/app/chat_service.py) corta el flujo inmediatamente (`llm_ms: 0.0`) y responde en `~28 ms` indicando que el asistente está limitado exclusivamente a soporte técnico TI.
- Si **supera `0.65`**, inyecta los top-3 artículos recuperados en el `SYSTEM_PROMPT` estricto (`temperature: 0.0`, `num_predict: 160`) prohibiendo inventar pasos o teclas fuera del contexto.

### Ejemplos Reales Medidos en Pruebas

| Tipo | Consulta de Prueba | Resultado | Score Máx. | Fuentes Recuperadas | Comportamiento Observado |
| :--- | :--- | :--- | :---: | :--- | :--- |
| **En dominio** | *"No puedo conectarme a la VPN de mi casa"* | `in_domain: true` | `0.84` | `TI-01`, `TI-03`, `TI-04` | Guía paso a paso sobre internet local, reinicio de VPN y router. |
| **En dominio** | *"Mi computadora se congela que me recomiendas?"* | `in_domain: true` | `0.80` | `TI-06`, `TI-24`, `TI-26` | Respuesta directa en `6.2 s` totales (con síntesis de voz). |
| **En dominio** | *"Outlook no envía correos"* | `in_domain: true` | `0.80` | `TI-10` | Verifica modo sin conexión, internet y reinicio de Outlook. |
| **En dominio** | *"Mi computadora se apagó de repente y no quiere volver a prender"* | `in_domain: true` | `0.76` | `TI-06`, `TI-26`, `TI-24` | Indica revisión de cable, tomacorriente y botón de encendido por 10 s. |
| **En dominio** | *"Olvidé mi contraseña corporativa y mi cuenta está bloqueada"* | `in_domain: true` | `0.69` | `TI-17`, `TI-14` | Explica recuperación de clave, espera de 15 min y contacto a soporte. |
| **Fuera de dominio** | *"¿Cómo preparo un arroz con pollo?"* | `in_domain: false` | `0.57` | `[]` | Rechazo inmediato en RAG (`llm_ms: 0.0 ms`, total `~28 ms`). |
| **Fuera de dominio** | *"Dame una receta para hacer paella"* | `in_domain: false` | `0.59` | `[]` | Rechazo inmediato en RAG (`llm_ms: 0.0 ms`, total `28.17 ms`). |

---

## 3. Pruebas de Conectividad (`localhost`, Offline y LAN) y Evidencias

### 3.1 Entorno `localhost` (`http://localhost:5173`)
El flujo completo de voz a voz (`Micrófono -> MediaRecorder WebM -> Whisper STT -> RAG NumPy -> Ollama Qwen 2.5 3B -> Piper WAV -> Reproducción automática`) funciona de extremo a extremo.

### 3.2 Prueba 100 % Offline (Sin Conexión a Internet)
Una vez descargados los modelos en los volúmenes Docker (`ollama_data`, `whisper_cache`, `tts_models`) y sin CDNs externos en el frontend:
- `Ollama` resuelve embeddings e inferencia exclusivamente dentro de la red `ti_assistant_net`.
- `Piper TTS` verifica la existencia local de `/app/models/tts/es_ES-davefx-medium.onnx` y `.onnx.json` antes de intentar descarga.
- `faster-whisper` carga el modelo `small` directamente desde `whisper_cache` incluso al simular ausencia total de conectividad hacia Hugging Face (`HF_ENDPOINT=http://127.0.0.1:9`).

### 3.3 Prueba en Red Local (LAN) desde Dispositivo Móvil

En [frontend/src/api.ts](frontend/src/api.ts), `getApiBaseUrl()` detecta automáticamente si el cliente accede desde una IP de red local y construye `http://${window.location.hostname}:8000` sin reconfigurar variables de entorno.

Al acceder desde un teléfono móvil en la red local a `http://192.168.107.17:5173`:
- El cliente resolvió dinámicamente la API hacia `http://192.168.107.17:8000` con estado **Backend + Ollama: En línea**.
- Por política de seguridad **Secure Context** de los navegadores modernos, `navigator.mediaDevices.getUserMedia()` se bloquea en orígenes HTTP distintos de `localhost` (requiere HTTPS o `localhost`). La interfaz detecta esta restricción, muestra un aviso claro al usuario y mantiene completamente operativo el **chat por texto con reproducción automática de audio Piper TTS**, junto con el panel de telemetría y fuentes RAG.

| Chat y Reproducción TTS desde Móvil en LAN | Panel de Telemetría y Fuentes RAG en LAN |
| :---: | :---: |
| ![Prueba LAN Chat](docs/evidencias/prueba_lan_chat.jpg) | ![Telemetría LAN](docs/evidencias/prueba_lan_telemetria.jpg) |

---

## 4. Análisis Comparativo Cloud (Azure) vs. Ejecución 100 % Local

Métricas medidas en el equipo de pruebas (**Intel Core i7-8700 6C/12T, 32 GB RAM DDR4, modo CPU** sin aceleración CUDA):

### 4.1 Métricas Reales Medidas en Local

- **Latencia por etapa:**
  - **STT (`faster-whisper`):** `~616–650 ms` (modelo `base`) / `~2,145 ms` (modelo `small`).
  - **RAG (embedding consulta + similitud coseno NumPy):** `28–40 ms`.
  - **LLM (`Ollama qwen2.5:3b` CPU):** `5.8 s – 11.6 s` (calentado/conversacional; `~60 tok/s` en evaluación de prompt y `~11–12 tok/s` en generación).
  - **TTS (`Piper es_ES-davefx-medium`):** `134–300 ms` (respuestas cortas/medias) hasta `~768 ms` en respuestas largas.
  - **Tiempo total:** `~6.2 s` (texto + TTS en LAN) hasta `~13.1 s` (flujo completo voz-a-voz), y **`~28 ms`** cuando el filtro RAG rechaza una consulta fuera de dominio.
- **Consumo de recursos en el equipo:**
  - **RAM en contenedores Docker:** `~2.8 GB` totales (`~2.1 GB` en Ollama para `qwen2.5:3b` + `nomic-embed-text` y `~700 MB` en el backend Python).
  - **CPU:** pico observado de **`57 %`** (`4.14 GHz`) durante inferencia activa en el Administrador de Tareas de Windows.
  - **VRAM dedicada:** **0 % de dependencia** (la GPU Radeon RX 560 del host no es utilizada por el pipeline CPU).

![Benchmark de Recursos](docs/evidencias/benchmark_recursos.png)

### 4.2 Comparativa Directa Local vs. Azure Cloud

| Dimensión | Ejecución 100 % Local (Este Proyecto) | Arquitectura Equivalente en Azure Cloud |
| :--- | :--- | :--- |
| **Latencia** | `6.2 s – 13.1 s` en CPU (`28 ms` en rechazo RAG). Depende del hardware local. | `1.0 s – 2.5 s` típicamente gracias a GPUs dedicadas en la nube. |
| **Consumo de Recursos** | `~2.8 GB` RAM Docker y picos de `57 %` CPU en el host local. | Cero consumo de cómputo en el equipo cliente (cómputo gestionado en Azure). |
| **Privacidad de Datos** | **Máxima (100 % privada):** audios, consultas y base de conocimiento nunca salen de la red local. | Requiere enviar audio y texto a endpoints externos bajo políticas de cumplimiento del proveedor. |
| **Dependencia de Red** | **Cero dependencia de internet** una vez descargados los modelos en volúmenes Docker. | Dependencia total de conexión a internet y disponibilidad de la región Azure. |
| **Costos** | **$0 USD por token/petición** (solo hardware y electricidad existentes). | Costo recurrente por minuto de audio STT/TTS, consultas en Azure AI Search y tokens en Azure OpenAI. |

---

## 5. Guía Rápida de Despliegue y Demostración

### Requisitos previos
- Docker Desktop / Docker Engine con `docker compose`.
- Conexión a internet **únicamente la primera vez** para descargar las imágenes, modelos de Ollama, caché de Whisper y voz Piper.

### Pasos de puesta en marcha

1. **Verificar variables de entorno:** el repositorio incluye [.env](.env) y [.env.example](.env.example) listos para desarrollo (`RAG_SIMILARITY_THRESHOLD=0.65`, `WHISPER_MODEL=small`, `LLM_MODEL=qwen2.5:3b`).

2. **Construir y levantar los servicios:**
   ```powershell
   # Modo desarrollo con recarga automática de código y kb.json:
   docker compose watch

   # O en segundo plano:
   docker compose up -d --build
   ```

3. **Descargar los modelos de Ollama (solo la primera vez):**
   ```powershell
   docker compose exec ollama ollama pull qwen2.5:3b
   docker compose exec ollama ollama pull nomic-embed-text
   ```
   *(El modelo `faster-whisper small` y la voz `es_ES-davefx-medium` de Piper se descargan automáticamente en el primer arranque del backend y quedan guardados en `whisper_cache` y `tts_models`.)*

4. **Acceder a la aplicación:**
   - **Frontend (con micrófono habilitado):** `http://localhost:5173`
   - **Backend API & Swagger:** `http://localhost:8000/docs`
   - **Healthcheck:** `http://localhost:8000/health`

5. **Apagar y volver a encender en modo 100 % offline:**
   ```powershell
   docker compose stop
   docker compose start
   ```

> **Advertencia importante:** **No ejecutes `docker compose down -v`**, ya que la bandera `-v` elimina los volúmenes persistentes (`ollama_data`, `whisper_cache`, `tts_models`) y obligaría a descargar todos los modelos nuevamente con internet.
