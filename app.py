# app.py
import os
import sys
import logging
import warnings

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["TRANSFORMERS_VERBOSITY"] = "error"
warnings.filterwarnings("ignore")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("sentence_transformers").setLevel(logging.ERROR)

import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

from src.database.database import initialize_services
from src.core.bot_logic import initialize_llm
from src.core.session_memory import initialize_session_memory
from src.ui.ui_components import render_chat_interface, render_analytics_sidebar

st.set_page_config(
    page_title="Cartpilot — Fresh Market & Pantry",
    page_icon="🧺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

_is_dark = st.session_state.dark_mode
_bg = "#121513" if _is_dark else "#FAF7F2"
_card = "#1A1F1C" if _is_dark else "#FFFFFF"
_card_alt = "#212723" if _is_dark else "#FAF7F2"
_user_bg = "#271E1A" if _is_dark else "#FDF3EE"
_user_border = "#5A382A" if _is_dark else "#F2D7CA"
_border = "#2A312D" if _is_dark else "#E6DFD5"
_border_strong = "#38413C" if _is_dark else "#DDD4C6"
_text = "#F3F1EC" if _is_dark else "#1F1D1A"
_text_body = "#DDD9D0" if _is_dark else "#2D2A26"
_muted = "#9AA39C" if _is_dark else "#7A7368"
_accent = "#D96B43" if _is_dark else "#C85A32"
_accent_hover = "#C25B35" if _is_dark else "#B14D28"
_green = "#5EB079" if _is_dark else "#2E6F40"
_btn_bg = "#212723" if _is_dark else "#FAF7F2"
_btn_hover = "#2A312D" if _is_dark else "#F1ECE3"

st.markdown(
    f"""
    <link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        /* ── Typography ── */
        html, body, p, input, textarea, button, label,
        h1, h2, h3, h4, h5, h6, a, li, td, th,
        [data-testid="stMarkdownContainer"] {{
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        }}

        /* ── Canvas ── */
        html, body, [data-testid="stAppViewContainer"], section.main {{
            background-color: {_bg} !important;
            color: {_text} !important;
        }}

        [data-testid="stAppViewBlockContainer"],
        .block-container {{
            max-width: 100% !important;
            width: 100% !important;
            margin: 0 !important;
            padding: 1rem 2rem 1.2rem 2rem !important;
            box-sizing: border-box !important;
        }}

        #MainMenu, footer, .stDeployButton, [data-testid="stAppDeployButton"], [data-testid="stDecoration"] {{
            display: none !important;
        }}
        header[data-testid="stHeader"] {{
            display: none !important;
        }}

        /* ── Editorial Masthead (Stacked Brand Lockup) ── */
        .app-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0 0 0.85rem 0;
            margin-bottom: 0.85rem;
            border-bottom: 1px solid {_border};
        }}
        .brand-lockup {{
            display: flex;
            align-items: center;
            gap: 13px;
        }}
        .brand-logo {{
            width: 38px;
            height: 38px;
            border-radius: 10px;
            background: {_card};
            border: 1px solid {_border_strong};
            display: flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
            box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        }}
        .brand-text {{
            display: flex;
            flex-direction: column;
            gap: 2px;
        }}
        .app-title {{
            font-family: 'Fraunces', Georgia, serif !important;
            font-size: 1.75rem;
            font-weight: 600;
            line-height: 1.05;
            letter-spacing: -0.025em;
            color: {_text};
        }}
        .app-subtitle {{
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: {_muted};
        }}

        /* ── Elevated Cards ── */
        .block-container div[data-testid="stVerticalBlockBorderWrapper"] {{
            border: 1px solid {_border} !important;
            background: {_card} !important;
            border-radius: 14px !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.04) !important;
            margin-bottom: 0.75rem !important;
        }}
        .block-container div[data-testid="stVerticalBlockBorderWrapper"] > div[data-testid="stVerticalBlock"] {{
            overflow-y: auto !important;
            padding: 0.65rem 0.85rem;
        }}

        /* ── Chat Bubbles ── */
        div[data-testid="stChatMessage"] {{
            padding: 0.8rem 1rem !important;
            margin-bottom: 0.45rem !important;
            border-radius: 12px !important;
            border: 1px solid transparent !important;
            background: transparent !important;
        }}
        div[data-testid="stChatMessage"]:has(.role-marker-assistant) {{
            background: {_card_alt} !important;
            border-color: {_border} !important;
        }}
        div[data-testid="stChatMessage"]:has(.role-marker-user) {{
            background: {_user_bg} !important;
            border-color: {_user_border} !important;
        }}
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {{
            line-height: 1.6 !important;
            font-size: 0.92rem !important;
            color: {_text_body} !important;
        }}
        div[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] strong {{
            color: {_text} !important;
            font-weight: 600;
        }}

        /* ── Chat Input ── */
        div[data-testid="stChatInput"] {{
            position: relative !important;
            padding: 0 !important;
            margin: 0.3rem auto 0 auto !important;
            width: 100% !important;
        }}
        div[data-testid="stChatInput"] > div {{
            display: flex !important;
            flex-direction: row !important;
            align-items: center !important;
            position: relative !important;
            height: 48px !important;
            min-height: 48px !important;
            max-height: 48px !important;
            padding: 0 50px 0 18px !important;
            border-radius: 12px !important;
            background: {_card} !important;
            border: 1px solid {_border_strong} !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.04) !important;
            box-sizing: border-box !important;
        }}
        div[data-testid="stChatInput"] [data-baseweb="base-input"],
        div[data-testid="stChatInput"] [data-baseweb="textarea"],
        div[data-testid="stChatInput"] > div > div:first-child {{
            flex: 1 1 auto !important;
            display: flex !important;
            align-items: center !important;
            height: 100% !important;
            padding: 0 !important;
            margin: 0 !important;
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
        }}
        div[data-testid="stChatInput"] textarea,
        textarea[data-testid="stChatInputTextArea"] {{
            flex: 1 !important;
            width: 100% !important;
            height: 26px !important;
            min-height: 26px !important;
            max-height: 26px !important;
            line-height: 26px !important;
            font-size: 0.93rem !important;
            color: {_text} !important;
            padding: 0 !important;
            margin: 0 !important;
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
            resize: none !important;
        }}
        div[data-testid="stChatInput"] [data-testid="stChatInputInstructions"],
        div[data-testid="stChatInput"] small {{
            display: none !important;
        }}
        button[data-testid="stChatInputSubmitButton"] {{
            position: absolute !important;
            right: 8px !important;
            top: 50% !important;
            transform: translateY(-50%) !important;
            height: 32px !important;
            width: 32px !important;
            border-radius: 9px !important;
            background: {_accent} !important;
            border: none !important;
            color: #FFFFFF !important;
        }}

        /* ── Buttons ── */
        .stButton > button {{
            border-radius: 9px !important;
            font-weight: 600 !important;
            font-size: 0.82rem !important;
            padding: 0.42rem 0.9rem !important;
            border: 1px solid {_border_strong} !important;
            background: {_btn_bg} !important;
            color: {_text} !important;
        }}
        .stButton > button:hover {{
            background: {_btn_hover} !important;
            border-color: {_muted} !important;
        }}
        .stButton > button[kind="primary"] {{
            background: {_accent} !important;
            border: 1px solid {_accent} !important;
            color: #FFFFFF !important;
        }}
        .stButton > button[kind="primary"]:hover {{
            background: {_accent_hover} !important;
            border-color: {_accent_hover} !important;
        }}

        /* ── Expander, Selectbox, Checkbox & Progress ── */
        div[data-testid="stExpander"] {{
            border: 1px solid {_border} !important;
            border-radius: 12px !important;
            background: {_card} !important;
            color: {_text} !important;
        }}
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {{
            background: {_card} !important;
            color: {_text} !important;
            border-radius: 12px !important;
        }}
        div[data-testid="stExpander"] summary:hover {{
            background: {_card_alt} !important;
        }}
        div[data-testid="stExpander"] summary p,
        div[data-testid="stExpander"] summary span,
        div[data-testid="stExpander"] summary svg {{
            color: {_text} !important;
        }}
        div[data-testid="stCheckbox"] label,
        div[data-testid="stCheckbox"] label p,
        div[data-testid="stCheckbox"] label span {{
            color: {_text} !important;
        }}
        div[data-testid="stSelectbox"] > div > div {{
            background-color: {_card} !important;
            color: {_text} !important;
            border-color: {_border_strong} !important;
        }}
        div[data-testid="stSelectbox"] > div > div * {{
            color: {_text} !important;
        }}
        div[data-testid="stSelectbox"] svg {{
            color: {_text} !important;
        }}
        div[data-testid="stCaptionContainer"],
        div[data-testid="stCaptionContainer"] * {{
            color: {_muted} !important;
        }}
        /* ── Hide internal voice audio bridge input offscreen ── */
        div[data-testid="stTextInput"]:has(input[aria-label="_voice_b64_bridge"]) {{
            position: fixed !important;
            left: -9999px !important;
            top: -9999px !important;
            width: 1px !important;
            height: 1px !important;
            opacity: 0 !important;
            pointer-events: none !important;
            overflow: hidden !important;
        }}
        div[data-testid="stAudioInput"] {{
            width: fit-content !important;
            max-width: 100% !important;
            margin: 2px 0 4px 0 !important;
        }}
        div[data-testid="stAudioInput"] > div {{
            background: {_accent} !important;
            border: 1px solid {_accent} !important;
            border-radius: 999px !important;
            padding: 3px 14px 3px 8px !important;
            min-height: 34px !important;
            height: 34px !important;
            width: fit-content !important;
            display: inline-flex !important;
            align-items: center !important;
            gap: 6px !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(200, 90, 50, 0.22) !important;
        }}
        div[data-testid="stAudioInput"] > div:hover {{
            background: {_accent_hover} !important;
            border-color: {_accent_hover} !important;
        }}
        div[data-testid="stAudioInput"] canvas {{
            display: none !important;
        }}
        div[data-testid="stAudioInput"] button,
        div[data-testid="stAudioInput"] button svg,
        div[data-testid="stAudioInput"] span,
        div[data-testid="stAudioInput"] p,
        div[data-testid="stAudioInput"] time {{
            color: #FFFFFF !important;
            background: transparent !important;
            font-weight: 600 !important;
            font-size: 0.8rem !important;
        }}
        div[data-testid="stAudioInput"] > div > div {{
            background: transparent !important;
        }}
        .stProgress > div > div > div > div {{
            background: {_accent} !important;
            border-radius: 6px !important;
        }}
        .stProgress > div > div {{
            background: {_green} !important;
            border-radius: 6px !important;
        }}
        ::-webkit-scrollbar {{ width: 5px; }}
        ::-webkit-scrollbar-track {{ background: transparent; }}
        ::-webkit-scrollbar-thumb {{ background: {_border_strong}; border-radius: 10px; }}
    </style>
    """,
    unsafe_allow_html=True,
)

if "app_ready" not in st.session_state:
    with st.spinner("Initializing services..."):
        load_dotenv(override=True)
        df, collection, embedder, analysis, bm25, records = initialize_services()
        llm = initialize_llm()

    if df is None:
        st.error("❌ Failed to load product data. Check CSV file.")
        st.stop()
    if collection is None or embedder is None:
        st.error("❌ Failed to initialize vector database or embeddings.")
        st.stop()
    if llm is None:
        st.warning("⚠️ No cloud LLM key configured. Running in offline catalog + deterministic NLP mode.")

    st.session_state.df = df
    st.session_state.df_analysis = analysis
    st.session_state.collection = collection
    st.session_state.embedder = embedder
    st.session_state.bm25 = bm25
    st.session_state.records = records
    st.session_state.llm = llm
    st.session_state.chat_history = []
    st.session_state.interest_score = 50
    st.session_state.interest_history = [50]
    st.session_state.query_log = []
    st.session_state.order = {}
    initialize_session_memory()
    st.session_state.app_ready = True

    st.toast("All services initialized!")
    st.rerun()

# Editorial Masthead + Upper-Right Dark Mode Toggle (Style B Stacked Brand Lockup)
hdr_left, hdr_right = st.columns([5.8, 1.0], vertical_alignment="center")
with hdr_left:
    st.markdown(
        f"""
        <div class="app-header">
            <div class="brand-lockup">
                <div class="brand-logo">
                    <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="{_accent}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">
                        <path d="M5 10h14l-1.5 9a2 2 0 0 1-2 1.7H8.5a2 2 0 0 1-2-1.7L5 10Z"/>
                        <path d="M8.5 10 10.5 5"/>
                        <path d="M15.5 10 13.5 5"/>
                        <path d="M12 10c0-2.5 2-4.5 4.5-4.5-.2 2.5-2 4.5-4.5 4.5Z" stroke="{_green}" fill="{_green}" fill-opacity="0.18"/>
                    </svg>
                </div>
                <div class="brand-text">
                    <div class="app-title">Cartpilot</div>
                    <div class="app-subtitle">FRESH MARKET &amp; PANTRY</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with hdr_right:
    toggle_label = "Light mode" if st.session_state.dark_mode else "Dark mode"
    if st.button(toggle_label, width="stretch", key="theme_toggle_btn"):
        st.session_state.dark_mode = not st.session_state.dark_mode
        st.rerun()

basket_col, main_col = st.columns([0.30, 0.70], gap="large")

with basket_col:
    render_analytics_sidebar(None)

render_chat_interface(main_col)