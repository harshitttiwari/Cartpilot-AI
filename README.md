# Cartpilot-AI

**Fresh Market & Pantry — Multilingual Voice & Text Grocery Assistant**

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.60%2B-C85A32?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Groq Whisper](https://img.shields.io/badge/Groq-Whisper_v3_Turbo-2E6F40?style=flat-square)](https://groq.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Hybrid_Search-1F1D1A?style=flat-square)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-7A7368?style=flat-square)](LICENSE)

**Cartpilot-AI** is a voice-first grocery shopping assistant built around a **deterministic cart state machine**, **Groq Whisper speech-to-text with silence auto-stop**, **dual-provider LLM failover** (Gemini → Groq), and **hybrid vector + BM25 catalog search** over 1,100+ supermarket products.

Unlike plain chatbots that invent prices or lose track of quantities, Cartpilot separates natural-language understanding from cart arithmetic so every subtotal, aisle grouping, removal, and checkout stays accurate.

---

## Highlights

- **Auto-Stop Groq Whisper Voice Input** — Click **Speak Command**, talk naturally in English (India/US) or Hindi/Hinglish, and the recorder detects ~1.5 seconds of silence via Web Audio API (`AnalyserNode` RMS), stops automatically, transcribes via `POST /api/transcribe` (`whisper-large-v3-turbo` with `whisper-large-v3` fallback), and submits directly into your order.
- **Generalized Multilingual NLP & Dual-Provider Failover** — Structured Pydantic intent parsing (`parse_intent_with_llm`) supporting multi-item splitting, self-corrections, compound add + remove, exclusion removals (*"remove everything except butter"*), suggestion acceptance (*"I like your suggestion"* / *"add both"*), and Hindi/Hinglish translation. Automatically fails over from Gemini to Groq (`openai/gpt-oss-120b`), short-circuits invalid keys to avoid wasted retries, and falls back to a deterministic parser backed by the live catalog vocabulary when cloud LLMs are unavailable.
- **Zero-Hallucination Cart State** — Exact quantities, subtotals, aisle sorting across 5 supermarket sections, contextual pronoun/ordinal resolution (`"add it"`, `"add both"`, `"add the second one"`), and explicit-intent guards against accidental cart clears.
- **Hybrid Search with Price Filtering** — Combines 384-dim `SentenceTransformers` embeddings in ChromaDB (70%) with singular/plural-expanded BM25 keyword scoring (30%). Expands the candidate pool before applying `min_price` / `max_price` filters so budget queries (*"under \$5"*) never drop affordable matches.
- **Editorial Storefront UI (Light & Dark Modes)** — Full-width **30% / 70%** two-column layout featuring a stacked **Cartpilot · Fresh Market & Pantry** masthead with a custom SVG emblem, a live **Market Basket** receipt card, an expandable **Sentiment & Intent** tracker with session sparkline, quick-tap starter prompts, queued browser **Voice replies (TTS)** that survive Streamlit reruns, and an instant top-right **Dark mode / Light mode** toggle.

---

## Architecture

```mermaid
flowchart LR
    Mic["Mic Audio (MediaRecorder + VAD)"] -->|"POST /api/transcribe"| Whisper["Groq Whisper v3 Turbo / v3"]
    Text["Typed / Quick-Tap Input"] --> Parser
    Whisper --> Parser["Structured Intent Parser\n(Gemini -> Groq -> Offline Fallback)"]
    Parser --> Router{"Deterministic State Router\n(session_memory.py)"}

    Router -->|"Add / Remove / Clear / Checkout"| Cart["Market Basket State\n(Exact Totals & Aisles)"]
    Router -->|"Search / Price & Dietary Filter"| Hybrid["Hybrid Search Engine\n(ChromaDB + BM25Okapi)"]
    Router -->|"Cross-Aisle Pairings"| Graph["Frequently Bought\nTogether Graph"]

    Cart --> UI["Streamlit Storefront UI\n(30/70 Split + Light/Dark Mode)"]
    Hybrid --> Concierge["AI Concierge Reply\n+ Queued Voice Replies (TTS)"]
    Graph --> UI
    Concierge --> UI
```

---

## Project Structure

```text
Cartpilot-AI/
├── app.py                        # Streamlit storefront UI, theme toggle & masthead
├── run_app.py                    # Dual-server launcher (FastAPI :8000 + Streamlit :8501)
├── requirements.txt              # Python dependencies
├── .env.example                  # API key & model configuration template
├── .streamlit/
│   └── config.toml               # Light base theme & server settings (fileWatcherType="none")
├── data/
│   └── grocery_shopping_catalog3.csv
└── src/
    ├── api/
    │   └── api.py                # FastAPI REST API (/health, /api/chat, /api/transcribe)
    ├── core/
    │   ├── bot_logic.py          # Dual-provider LLM adapter, Pydantic parser & offline fallback
    │   ├── session_memory.py     # Deterministic cart engine, smart suggestions & reference resolver
    │   ├── interest_model.py     # ML sentiment/intent classifier (embeddings + logistic regression)
    │   └── log.py                # Structured event logging (foodiebot.log)
    ├── database/
    │   ├── data_pipeline.py      # Catalog loading, cleaning & co-occurrence recommendation graph
    │   └── database.py           # ChromaDB collection & BM25 index initialization
    └── ui/
        ├── ui_components.py      # 30% basket/sentiment panel, 70% chat & hybrid search wrapper
        └── voice_component.py    # Auto-stop MediaRecorder, Groq Whisper STT & TTS sanitization
```

---

## Quickstart

### 1. Clone & Install

```powershell
git clone https://github.com/harshitttiwari/Cartpilot-AI.git
cd Cartpilot-AI
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment (`.env`)

Copy `.env.example` to `.env` and add your API keys:

```env
# Primary Gemini LLM Key (optional if using Groq)
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash-lite

# Groq Key (used for Whisper voice transcription + LLM failover)
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-120b
```

> `GROQ_API_KEY` is required for **Speak Command** (Groq Whisper STT). If no cloud LLM key is configured, the app still boots and handles catalog search and cart commands using the deterministic offline parser.

### 3. Run the Full Stack

```powershell
.\venv\Scripts\python.exe run_app.py
```

- **Web UI:** http://localhost:8501 *(open on `localhost` and allow microphone permission for voice input)*
- **REST API Root:** http://127.0.0.1:8000/
- **Swagger API Docs:** http://127.0.0.1:8000/docs

> Always use `run_app.py` (rather than `streamlit run app.py` alone) so the FastAPI `POST /api/transcribe` endpoint is running for auto-stop Groq Whisper transcription.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service summary with links to the Web UI and Swagger docs. |
| `GET` | `/health` | Health check returning catalog size and embedding model status. |
| `POST` | `/api/transcribe` | Accepts multipart audio (`file`, `lang`) and returns Groq Whisper transcription JSON (`{"text": "..."}`). |
| `POST` | `/api/chat` | Runs the full intent parsing, cart state resolution, hybrid search, smart suggestions, and sentiment scoring pipeline. |

---

## Example Commands

| Scenario | Voice / Text Command | Behavior |
| :--- | :--- | :--- |
| **Multi-item add** | *"Add 2 apples, milk, and bread"* | Splits items, extracts quantities, computes exact subtotal, and surfaces cross-aisle pairings. |
| **Accept suggestions** | *"Add both"* / *"I like your suggestion"* | Resolves active suggestions via `target_reference` and adds them deterministically to the basket. |
| **Exclusion removal** | *"Remove everything except butter"* | Uses `remove_items` / exclusion matching to keep butter and remove the rest. |
| **Hindi / Hinglish** | *"2 kilo pyaj aur ek packet doodh add kar do"* | Normalizes Hindi product names and groups them into Produce and Dairy aisles. |
| **Price-filtered browse** | *"Show organic dairy under \$10"* | Expands the hybrid candidate pool before filtering by price and dietary tags. |
| **Combined checkout** | *"Add 1 butter and checkout"* | Adds the item, confirms the order total, and clears the basket. |

---

## Tech Stack

- **UI & Audio:** Streamlit, HTML5 `MediaRecorder`, Web Audio API (`AnalyserNode` VAD), browser SpeechSynthesis TTS, custom Light/Dark editorial CSS (`Fraunces` + `Plus Jakarta Sans`)
- **Voice & LLMs:** Groq Whisper (`whisper-large-v3-turbo` / `whisper-large-v3`), Google Gemini (`google-genai`), Groq LLM (`openai/gpt-oss-120b`), Pydantic structured outputs
- **Retrieval & ML:** ChromaDB, `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`), `rank-bm25`, `scikit-learn`
- **Backend:** FastAPI, Uvicorn, Python 3.11

---

## Notes & Troubleshooting

- **`401 Invalid API Key` on voice input:** Replace `GROQ_API_KEY` in `.env` with an active key from https://console.groq.com/keys. `load_dotenv(override=True)` ensures `.env` overrides stale OS variables.
- **UI changes not showing after editing Python files:** `.streamlit/config.toml` sets `fileWatcherType = "none"` to avoid Streamlit's watcher scanning `transformers` vision submodules. Restart `.\venv\Scripts\python.exe run_app.py` to load code changes.
- **Microphone blocked:** Open the app at `http://localhost:8501` (not `127.0.0.1`) and grant microphone permission in Chrome or Edge.

---

## License

MIT License © 2026 Harshit Tiwari
