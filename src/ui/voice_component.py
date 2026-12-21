# voice_component.py
import base64
import hashlib
import os
import re
import socket
import unicodedata
import warnings
from typing import Optional

import streamlit as st
import streamlit.components.v1 as components
from groq import Groq

SUPPORTED_LANGUAGES = {
    "English (India)": "en-IN",
    "English (US)": "en-US",
    "Hindi (हिंदी)": "hi-IN",
}

_GROQ_WHISPER_MODELS = (
    "whisper-large-v3-turbo",
    "whisper-large-v3",
)

_GROCERY_STT_PROMPT = (
    "Grocery shopping voice command in English, Hindi, or Hinglish: "
    "milk, bread, eggs, apples, bananas, pineapple, butter, cheese, onions, "
    "tomatoes, rice, tea, coffee, sugar, add, remove, clear cart, checkout."
)


def _get_groq_api_key() -> Optional[str]:
    val = os.getenv("GROQ_API_KEY")
    if val:
        return val
    try:
        if hasattr(st, "secrets") and "GROQ_API_KEY" in st.secrets:
            return st.secrets["GROQ_API_KEY"]
    except Exception:
        pass
    return None


@st.cache_resource
def _get_groq_stt_client(api_key: str) -> Groq:
    return Groq(api_key=api_key)


def transcribe_audio_with_groq(
    audio_bytes: bytes,
    lang_code: str = "en-IN",
    filename: str = "voice_command.webm",
) -> str:
    """
    Transcribes recorded microphone audio using Groq Whisper (whisper-large-v3-turbo
    with whisper-large-v3 fallback).
    """
    if not audio_bytes:
        return ""

    api_key = _get_groq_api_key()
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Unable to transcribe audio.")

    client = _get_groq_stt_client(api_key)
    whisper_lang = (lang_code or "en").split("-")[0].lower()
    if whisper_lang not in {"en", "hi"}:
        whisper_lang = "en"

    last_err = None
    for model_name in _GROQ_WHISPER_MODELS:
        try:
            transcription = client.audio.transcriptions.create(
                file=(filename, audio_bytes),
                model=model_name,
                language=whisper_lang,
                prompt=_GROCERY_STT_PROMPT,
                response_format="text",
                temperature=0.0,
            )
            text = transcription.strip() if isinstance(transcription, str) else getattr(transcription, "text", "").strip()
            if text:
                return text
        except Exception as e:
            last_err = e
            continue

    raise RuntimeError(f"Groq Whisper transcription failed: {last_err}")


def _get_transcribe_api_url() -> Optional[str]:
    """
    Returns the backend /api/transcribe URL when available:
    1. TRANSCRIBE_API_URL from env or Streamlit Secrets.
    2. http://127.0.0.1:8000/api/transcribe when running locally with FastAPI.
    3. None (uses the built-in hidden base64 bridge -> Python Groq Whisper).
    """
    configured = os.getenv("TRANSCRIBE_API_URL")
    if not configured:
        try:
            if hasattr(st, "secrets") and "TRANSCRIBE_API_URL" in st.secrets:
                configured = st.secrets["TRANSCRIBE_API_URL"]
        except Exception:
            pass
    if configured:
        base = str(configured).strip().rstrip("/")
        return base if base.endswith("/api/transcribe") else f"{base}/api/transcribe"

    try:
        headers = getattr(getattr(st, "context", None), "headers", None) or {}
        host = str(headers.get("Host") or headers.get("host") or "").lower()
        if host and not ("localhost" in host or "127.0.0.1" in host):
            return None
    except Exception:
        pass

    try:
        with socket.create_connection(("127.0.0.1", 8000), timeout=0.08):
            return "http://127.0.0.1:8000/api/transcribe"
    except OSError:
        return None


def _is_local_transcribe_api_available() -> bool:
    return _get_transcribe_api_url() is not None


def _decode_and_transcribe_bridge_payload(payload: str) -> Optional[str]:
    """
    Decodes 'nonce|lang|base64_audio' from the hidden offscreen bridge input
    and transcribes it server-side with Groq Whisper.
    """
    if not payload or "|" not in payload:
        return None
    parts = payload.split("|", 2)
    if len(parts) != 3:
        return None
    _, lang_code, b64_audio = parts
    if not b64_audio:
        return None
    audio_bytes = base64.b64decode(b64_audio)
    if len(audio_bytes) < 500:
        return None
    return transcribe_audio_with_groq(
        audio_bytes=audio_bytes,
        lang_code=lang_code or "en-IN",
        filename="voice_command.webm",
    )


def render_voice_controller() -> Optional[str]:
    """
    Renders the exact Speak Command + Stop + auto-stop status bar everywhere:
    - Uses MediaRecorder + Web Audio API AnalyserNode to auto-stop ~1.5s after silence.
    - When FastAPI /api/transcribe is reachable (local run_app.py or TRANSCRIBE_API_URL),
      POSTs the audio directly to that endpoint.
    - On Streamlit Community Cloud (no separate backend), sends the compact Opus WebM
      recording through a hidden offscreen bridge input and transcribes server-side
      in Python with Groq Whisper (API key stays 100% private on the server).
    """
    if "tts_enabled" not in st.session_state:
        st.session_state.tts_enabled = True

    if "selected_voice_lang" not in st.session_state:
        st.session_state.selected_voice_lang = "en-IN"

    if "last_processed_audio_hash" not in st.session_state:
        st.session_state.last_processed_audio_hash = None

    if "last_voice_status" not in st.session_state:
        st.session_state.last_voice_status = "Click Speak — auto-stops when you pause"

    groq_ready = bool(_get_groq_api_key())
    transcribe_url = _get_transcribe_api_url() or ""
    captured_transcript: Optional[str] = None

    with st.container():
        ctrl_col1, ctrl_col2 = st.columns([1.5, 1.0])

        with ctrl_col1:
            lang_label = st.selectbox(
                "Language",
                options=list(SUPPORTED_LANGUAGES.keys()),
                index=0,
                key="voice_language_select",
                label_visibility="collapsed",
                help="Spoken language for voice input",
            )
            lang_code = SUPPORTED_LANGUAGES[lang_label]
            st.session_state.selected_voice_lang = lang_code

        with ctrl_col2:
            st.session_state.tts_enabled = st.checkbox(
                "Voice replies",
                value=st.session_state.tts_enabled,
                help="Speak order confirmations aloud",
            )

        # Hidden offscreen text input used as browser->Python audio bridge on Streamlit Cloud
        if not transcribe_url:
            bridge_val = st.text_input(
                "_voice_b64_bridge",
                key="_voice_b64_bridge",
                label_visibility="collapsed",
            )
            if bridge_val:
                payload_hash = hashlib.sha256(bridge_val.encode("utf-8", errors="ignore")).hexdigest()
                if payload_hash != st.session_state.last_processed_audio_hash:
                    st.session_state.last_processed_audio_hash = payload_hash
                    with st.spinner("Transcribing with Groq Whisper..."):
                        try:
                            txt = _decode_and_transcribe_bridge_payload(bridge_val)
                            if txt:
                                st.session_state.last_voice_status = f'Heard: "{txt}"'
                                captured_transcript = txt
                            else:
                                st.session_state.last_voice_status = "No speech recognized."
                        except Exception as e:
                            err_msg = str(e)
                            if "401" in err_msg or "invalid_api_key" in err_msg.lower():
                                st.session_state.last_voice_status = "Invalid GROQ_API_KEY (401)"
                                st.error("Your `GROQ_API_KEY` was rejected by Groq (401 Invalid API Key). Update it in Streamlit Secrets or `.env`.")
                            else:
                                st.session_state.last_voice_status = "Transcription failed — try again"
                                st.warning(f"Voice transcription failed: {e}")

        is_dark = st.session_state.get("dark_mode", False)
        stop_bg = "#212723" if is_dark else "#F1ECE3"
        stop_fg = "#F3F1EC" if is_dark else "#1F1D1A"
        stop_bd = "#38413C" if is_dark else "#DDD4C6"
        stop_hv = "#2A312D" if is_dark else "#E7DFD2"
        status_fg = "#9AA39C" if is_dark else "#5C574F"
        safe_status = (
            st.session_state.last_voice_status
            .replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )

        mic_html = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                * {{ box-sizing: border-box; margin: 0; padding: 0; }}
                body {{
                    font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
                    background: transparent;
                    display: flex;
                    align-items: center;
                    gap: 10px;
                    padding: 4px 2px;
                }}
                .mic-btn {{
                    background: #C85A32;
                    color: #FAF7F2;
                    border: none;
                    border-radius: 999px;
                    padding: 7px 16px;
                    font-size: 12.5px;
                    font-weight: 600;
                    cursor: pointer;
                    display: inline-flex;
                    align-items: center;
                    gap: 6px;
                    transition: background 0.15s ease, transform 0.15s ease;
                    outline: none;
                    white-space: nowrap;
                }}
                .mic-btn:hover {{ background: #B14D28; transform: translateY(-1px); }}
                .mic-btn.listening {{
                    background: #9E3B1C;
                    box-shadow: 0 0 0 4px rgba(200, 90, 50, 0.22);
                }}
                .mic-btn:disabled {{ opacity: 0.45; cursor: not-allowed; }}
                .stop-btn {{
                    background: {stop_bg};
                    color: {stop_fg};
                    border: 1px solid {stop_bd};
                    border-radius: 999px;
                    padding: 7px 13px;
                    font-size: 12px;
                    font-weight: 600;
                    cursor: pointer;
                    outline: none;
                    white-space: nowrap;
                }}
                .stop-btn:hover {{ background: {stop_hv}; }}
                .status {{
                    font-size: 12px;
                    color: {status_fg};
                    display: inline-flex;
                    align-items: center;
                    gap: 6px;
                    white-space: nowrap;
                    overflow: hidden;
                    text-overflow: ellipsis;
                }}
                .meter {{
                    display: none;
                    width: 8px;
                    height: 8px;
                    border-radius: 50%;
                    background: #C85A32;
                    flex-shrink: 0;
                    animation: pulse 1.1s infinite;
                }}
                @keyframes pulse {{
                    0%, 100% {{ transform: scale(1); opacity: 1; }}
                    50% {{ transform: scale(1.35); opacity: 0.45; }}
                }}
            </style>
        </head>
        <body>
            <button id="micBtn" class="mic-btn" onclick="toggleRecording()" {"disabled" if not groq_ready else ""}>
                <span id="micLabel">Speak Command</span>
            </button>
            <button id="stopBtn" class="stop-btn" onclick="manualStop()">Stop</button>
            <div class="status">
                <span id="recDot" class="meter"></span>
                <span id="statusText">{safe_status}</span>
            </div>

            <script>
                const TRANSCRIBE_URL = "{transcribe_url}";
                const LANG_CODE = "{lang_code}";
                let mediaRecorder = null;
                let audioStream = null;
                let audioCtx = null;
                let vadTimer = null;
                let maxTimer = null;
                let chunks = [];
                let isRecording = false;
                let speechDetected = false;
                let silenceStart = null;

                function stopAllSpeech() {{
                    try {{
                        if ('speechSynthesis' in window) window.speechSynthesis.cancel();
                        if (window.parent && 'speechSynthesis' in window.parent) window.parent.speechSynthesis.cancel();
                    }} catch (e) {{}}
                }}

                function setUI(recording, msg) {{
                    const btn = document.getElementById('micBtn');
                    const lbl = document.getElementById('micLabel');
                    const dot = document.getElementById('recDot');
                    const st = document.getElementById('statusText');
                    if (recording) {{
                        btn.classList.add('listening');
                        lbl.innerText = 'Listening...';
                        dot.style.display = 'inline-block';
                    }} else {{
                        btn.classList.remove('listening');
                        lbl.innerText = 'Speak Command';
                        dot.style.display = 'none';
                    }}
                    if (msg) st.innerText = msg;
                }}

                function cleanupAudio() {{
                    if (vadTimer) {{ clearInterval(vadTimer); vadTimer = null; }}
                    if (maxTimer) {{ clearTimeout(maxTimer); maxTimer = null; }}
                    if (audioCtx) {{
                        try {{ audioCtx.close(); }} catch (e) {{}}
                        audioCtx = null;
                    }}
                    if (audioStream) {{
                        audioStream.getTracks().forEach(t => t.stop());
                        audioStream = null;
                    }}
                }}

                function submitToChat(text) {{
                    try {{
                        const parentDoc = window.parent.document;
                        const chatTextarea = parentDoc.querySelector('textarea[data-testid="stChatInputTextArea"]');
                        if (!chatTextarea) return;
                        const nativeSetter = Object.getOwnPropertyDescriptor(window.parent.HTMLTextAreaElement.prototype, "value")?.set ||
                                             Object.getOwnPropertyDescriptor(window.HTMLTextAreaElement.prototype, "value")?.set;
                        if (nativeSetter) nativeSetter.call(chatTextarea, text);
                        else chatTextarea.value = text;

                        chatTextarea.dispatchEvent(new Event('input', {{ bubbles: true }}));
                        chatTextarea.dispatchEvent(new Event('change', {{ bubbles: true }}));

                        setTimeout(() => {{
                            const sendBtn = parentDoc.querySelector('button[data-testid="stChatInputSubmitButton"]');
                            if (sendBtn) {{
                                sendBtn.removeAttribute('disabled');
                                sendBtn.click();
                            }}
                        }}, 150);
                    }} catch (err) {{
                        console.error("Submit error:", err);
                    }}
                }}

                function sendBlobToPythonBridge(blob) {{
                    const reader = new FileReader();
                    reader.onloadend = () => {{
                        try {{
                            const dataUrl = String(reader.result || '');
                            const base64 = dataUrl.includes(',') ? dataUrl.split(',')[1] : dataUrl;
                            const payload = Date.now() + '|' + LANG_CODE + '|' + base64;
                            const parentDoc = window.parent.document;
                            const bridgeInput = parentDoc.querySelector('input[aria-label="_voice_b64_bridge"]');
                            if (!bridgeInput) {{
                                setUI(false, 'Voice bridge unavailable.');
                                return;
                            }}
                            const nativeSetter = Object.getOwnPropertyDescriptor(window.parent.HTMLInputElement.prototype, "value")?.set ||
                                                 Object.getOwnPropertyDescriptor(window.HTMLInputElement.prototype, "value")?.set;
                            if (nativeSetter) nativeSetter.call(bridgeInput, payload);
                            else bridgeInput.value = payload;

                            bridgeInput.dispatchEvent(new Event('input', {{ bubbles: true }}));
                            bridgeInput.dispatchEvent(new Event('change', {{ bubbles: true }}));
                            bridgeInput.dispatchEvent(new KeyboardEvent('keydown', {{
                                key: 'Enter',
                                code: 'Enter',
                                keyCode: 13,
                                which: 13,
                                bubbles: true,
                                cancelable: true,
                            }}));
                            setUI(false, 'Transcribing with Groq Whisper...');
                        }} catch (err) {{
                            setUI(false, 'Could not send audio to server.');
                        }}
                    }};
                    reader.readAsDataURL(blob);
                }}

                async function finishAndTranscribe() {{
                    if (!mediaRecorder || mediaRecorder.state === 'inactive') return;
                    isRecording = false;
                    setUI(false, 'Transcribing with Groq Whisper...');
                    mediaRecorder.stop();
                }}

                function manualStop() {{
                    stopAllSpeech();
                    if (isRecording) {{
                        finishAndTranscribe();
                    }} else {{
                        setUI(false, 'Stopped');
                    }}
                }}

                async function toggleRecording() {{
                    stopAllSpeech();
                    if (isRecording) {{
                        finishAndTranscribe();
                        return;
                    }}
                    try {{
                        audioStream = await navigator.mediaDevices.getUserMedia({{ audio: true }});
                        chunks = [];
                        speechDetected = false;
                        silenceStart = null;

                        const mimeType = MediaRecorder.isTypeSupported('audio/webm;codecs=opus')
                            ? 'audio/webm;codecs=opus'
                            : 'audio/webm';
                        mediaRecorder = new MediaRecorder(audioStream, {{
                            mimeType,
                            audioBitsPerSecond: 16000,
                        }});

                        mediaRecorder.ondataavailable = (e) => {{
                            if (e.data && e.data.size > 0) chunks.push(e.data);
                        }};

                        mediaRecorder.onstop = async () => {{
                            cleanupAudio();
                            const blob = new Blob(chunks, {{ type: mimeType }});
                            if (blob.size < 600) {{
                                setUI(false, 'No speech detected. Try again.');
                                return;
                            }}
                            if (!TRANSCRIBE_URL) {{
                                sendBlobToPythonBridge(blob);
                                return;
                            }}
                            try {{
                                const form = new FormData();
                                form.append('file', blob, 'voice_command.webm');
                                form.append('lang', LANG_CODE);
                                const resp = await fetch(TRANSCRIBE_URL, {{
                                    method: 'POST',
                                    body: form,
                                }});
                                const data = await resp.json();
                                if (!resp.ok) {{
                                    setUI(false, data.detail || 'Transcription failed');
                                    return;
                                }}
                                const txt = (data.text || '').trim();
                                if (txt) {{
                                    setUI(false, 'Heard: "' + txt + '"');
                                    submitToChat(txt);
                                }} else {{
                                    setUI(false, 'No speech recognized.');
                                }}
                            }} catch (err) {{
                                setUI(false, 'Transcription server unreachable.');
                            }}
                        }};

                        // Web Audio API Silence Detection (auto-stop ~1.5s after speech ends)
                        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
                        const source = audioCtx.createMediaStreamSource(audioStream);
                        const analyser = audioCtx.createAnalyser();
                        analyser.fftSize = 1024;
                        source.connect(analyser);
                        const dataArray = new Uint8Array(analyser.fftSize);

                        isRecording = true;
                        mediaRecorder.start(200);
                        setUI(true, 'Listening... will auto-stop on pause');

                        const startTime = Date.now();
                        vadTimer = setInterval(() => {{
                            if (!isRecording) return;
                            analyser.getByteTimeDomainData(dataArray);
                            let sumSq = 0;
                            for (let i = 0; i < dataArray.length; i++) {{
                                const v = (dataArray[i] - 128) / 128.0;
                                sumSq += v * v;
                            }}
                            const rms = Math.sqrt(sumSq / dataArray.length);
                            const now = Date.now();

                            if (rms > 0.022) {{
                                speechDetected = true;
                                silenceStart = null;
                            }} else if (speechDetected) {{
                                if (!silenceStart) silenceStart = now;
                                else if (now - silenceStart > 1500) {{
                                    finishAndTranscribe();
                                }}
                            }} else if (now - startTime > 6000) {{
                                finishAndTranscribe();
                            }}
                        }}, 120);

                        maxTimer = setTimeout(() => {{
                            if (isRecording) finishAndTranscribe();
                        }}, 15000);
                    }} catch (err) {{
                        cleanupAudio();
                        setUI(false, 'Mic blocked or unavailable. Allow mic in browser.');
                    }}
                }}
            </script>
        </body>
        </html>
        """
        _safe_html_render(mic_html, height=46)

    return captured_transcript


def _safe_html_render(html_content: str, height: int = 0):
    """Safe HTML / component renderer across Streamlit versions."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if hasattr(st, "iframe"):
            st.iframe(html_content, height=max(1, height) if height > 0 else 1)
        else:
            components.html(html_content, height=height)


def sanitize_text_for_speech(text: str) -> str:
    """
    Sanitizes raw AI response text for natural-sounding Text-to-Speech.
    """
    if not text:
        return ""

    t = str(text)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"https?://\S+", "", t)
    t = re.sub(r"```[\s\S]*?```", "", t)
    t = re.sub(r"`([^`]+)`", r"\1", t)
    t = re.sub(r";", ", ", t)
    t = re.sub(r"\s*:\s*", ", ", t)
    t = re.sub(r"\|", ", ", t)
    t = re.sub(r"(?:\s|^)(?:[:;=8][\-o\*\']?[)\]\(\[dDpP/\:\}\{@\|\\]|<3)(?:\s|$)", " ", t)
    t = re.sub(r"^[#\s\*\->•–+]+", "", t, flags=re.MULTILINE)
    t = re.sub(r"[\*\_~`#>•–—]", " ", t)

    clean_chars = []
    for char in t:
        cat = unicodedata.category(char)
        if cat.startswith(("L", "N", "Z")) or char in " .,?!$%-":
            clean_chars.append(char)
        else:
            clean_chars.append(" ")
    t = "".join(clean_chars)

    t = re.sub(r"\s*,\s*", ", ", t)
    t = re.sub(r",(\s*,)+", ",", t)
    t = re.sub(r"\s*\.\s*", ". ", t)
    t = re.sub(r"\.(\s*\.)+", ".", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def render_tts_speaker(text_to_speak: str):
    """
    Speaks the assistant's confirmation and smart suggestions aloud using browser Text-to-Speech.
    """
    if not text_to_speak or not st.session_state.get("tts_enabled", True):
        return

    clean_text = sanitize_text_for_speech(text_to_speak)
    if not clean_text:
        return

    js_safe_text = clean_text.replace("\\", "\\\\").replace('"', '\\"').replace("'", "\\'")
    tts_lang = st.session_state.get("selected_voice_lang", "en-US")

    tts_html = f"""
    <!DOCTYPE html>
    <html>
    <body>
        <script>
            try {{
                if ('speechSynthesis' in window) window.speechSynthesis.cancel();
                if (window.parent && 'speechSynthesis' in window.parent) window.parent.speechSynthesis.cancel();
                const utterance = new SpeechSynthesisUtterance("{js_safe_text}");
                utterance.lang = "{tts_lang}";
                utterance.rate = 1.05;
                utterance.pitch = 1.0;
                window.speechSynthesis.speak(utterance);
            }} catch(e) {{}}
        </script>
    </body>
    </html>
    """
    _safe_html_render(tts_html, height=0)
