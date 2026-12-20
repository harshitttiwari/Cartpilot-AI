# bot_logic.py
import os
import re
import json
from types import SimpleNamespace
from typing import Literal, List, Optional
import streamlit as st
from pydantic import BaseModel, Field
from google import genai
from groq import Groq
from src.core.log import log_llm_provider, log_llm_failover, log_intent_parsed, log_interest_score


# ---------------------------------------------------------------------------
# LLM Initialization (Gemini with Groq Fallback)
# ---------------------------------------------------------------------------

@st.cache_resource
def initialize_llm():
    """
    Initializes a dual-provider LLM adapter.
    Primary: Gemini (google-genai)
    Fallback: Groq llama-3.3-70b-versatile (on 429 / quota errors)
    """
    def _get_secret_or_env(key: str, default=None):
        val = os.getenv(key)
        if val:
            return val
        try:
            if hasattr(st, "secrets") and key in st.secrets:
                return st.secrets[key]
        except Exception:
            pass
        return default

    gemini_key = _get_secret_or_env("GEMINI_API_KEY")
    groq_key = _get_secret_or_env("GROQ_API_KEY")
    model_name = _get_secret_or_env("GEMINI_MODEL", "gemini-2.5-flash-lite")
    groq_model = _get_secret_or_env("GROQ_MODEL", "llama-3.3-70b-versatile")

    gemini_client = None    
    groq_client = None

    if gemini_key:
        try:
            gemini_client = genai.Client(api_key=gemini_key)
        except Exception as e:
            st.warning(f"⚠️ Gemini init failed: {e}. Will rely on Groq only.")
    else:
        st.warning("⚠️ GEMINI_API_KEY not set — Gemini unavailable.")

    if groq_key:
        try:
            groq_client = Groq(api_key=groq_key)
        except Exception as e:
            st.warning(f"⚠️ Groq init failed: {e}.")
    else:
        st.warning("⚠️ GROQ_API_KEY not set — Groq fallback unavailable.")

    if gemini_client is None and groq_client is None:
        st.error("❌ No LLM provider available. Set GEMINI_API_KEY or GROQ_API_KEY.")
        return None

    return _DualProviderAdapter(
        gemini_client=gemini_client,
        gemini_model=model_name,
        groq_client=groq_client,
        groq_model=groq_model,
    )


class _DualProviderAdapter:
    """
    Tries Gemini first. On quota / rate-limit errors (429 / RESOURCE_EXHAUSTED)
    automatically falls back to Groq llama-3.3-70b-versatile.
    """
    def __init__(self, gemini_client, gemini_model, groq_client, groq_model):
        self.gemini_client = gemini_client
        self.gemini_model = gemini_model
        self.groq_client = groq_client
        self.groq_model = groq_model

    def invoke(self, prompt: str) -> SimpleNamespace:
        # 1. Try Gemini models
        if self.gemini_client:
            gemini_models = [
                self.gemini_model,
                "gemini-2.5-flash-lite",
                "gemini-2.5-flash",
                "gemini-2.0-flash",
            ]
            seen_gemini = set()
            ordered_gemini = [m for m in gemini_models if m and not (m in seen_gemini or seen_gemini.add(m))]

            for g_model in ordered_gemini:
                try:
                    response = self.gemini_client.models.generate_content(
                        model=g_model,
                        contents=prompt,
                        config={"temperature": 0.2},
                    )
                    log_llm_provider("Gemini Flash", g_model)
                    return SimpleNamespace(content=getattr(response, "text", ""))
                except Exception as e:
                    error_str = str(e)
                    if "api key not valid" in error_str.lower() or "api_key_invalid" in error_str.lower():
                        log_llm_failover("Gemini Flash", "Groq", "Invalid Gemini API key — disabling Gemini for session")
                        self.gemini_client = None
                        break
                    if _is_quota_error(error_str):
                        log_llm_failover("Gemini Flash", "Groq Llama", "Quota Exceeded (429)")
                    else:
                        log_llm_failover("Gemini Flash", "Groq Llama", f"{type(e).__name__}: {error_str[:120]}")
                    continue

        # 2. Try Groq fast fallback models
        if self.groq_client:
            groq_models = [
                "openai/gpt-oss-120b",
                self.groq_model,
                "llama-3.3-70b-versatile",
                "llama-3.1-8b-instant",
            ]
            # Deduplicate while preserving priority order
            seen_groq = set()
            ordered_groq = [m for m in groq_models if m and not (m in seen_groq or seen_groq.add(m))]

            for q_model in ordered_groq:
                try:
                    completion = self.groq_client.chat.completions.create(
                        model=q_model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.2,
                        max_tokens=1024,
                    )
                    log_llm_provider("Groq Fallback", q_model)
                    text = completion.choices[0].message.content or ""
                    if text:
                        return SimpleNamespace(content=text)
                except Exception as e:
                    log_llm_failover(f"Groq ({q_model})", "Next Fallback", f"{type(e).__name__}: {str(e)[:120]}")
                    continue

        raise RuntimeError("LLM services temporarily unavailable. Please try again.")


def _is_quota_error(error_str: str) -> bool:
    signals = ["429", "RESOURCE_EXHAUSTED", "quota", "rate limit", "rate_limit"]
    lowered = error_str.lower()
    return any(s in lowered for s in signals)


# ---------------------------------------------------------------------------
# Multilingual NLP Intent & Entity Schema
# ---------------------------------------------------------------------------

class ItemSpec(BaseModel):
    item_name: str
    quantity: int = 1
    unit_hint: Optional[str] = None


class ParsedUserIntent(BaseModel):
    action: Literal["ADD_TO_CART", "REMOVE_ITEM", "VIEW_MENU", "VIEW_CART", "CLEAR_CART", "CHECKOUT", "GENERAL"] = "GENERAL"
    items: List[ItemSpec] = Field(default_factory=list)
    remove_items: List[str] = Field(default_factory=list)
    dietary_preferences: List[str] = Field(default_factory=list)
    category_preference: Optional[str] = None
    target_reference: Optional[str] = None
    max_price: Optional[float] = None
    min_price: Optional[float] = None
    language_detected: str = "en"
    cleaned_search_query: str = ""
    is_request_for_new_options: bool = False


def parse_intent_with_llm(llm, user_text: str, current_cart_items: Optional[List[dict]] = None) -> ParsedUserIntent:
    """
    Parses user voice or text input using LLM into structured Pydantic schema.
    Dynamically resolves speech homophones, multilingual context, and references using active cart state.
    """
    if not user_text or not user_text.strip():
        return ParsedUserIntent()

    cart_summary = "Empty (0 items)"
    if current_cart_items:
        cart_summary = ", ".join(f"{it.get('quantity', 1)}x {it.get('name', '')}" for it in current_cart_items)

    prompt = f"""
You are an intelligent NLP Parser and Conversational Reasoner for Cartpilot Assistant.
Analyze the user's voice message with awareness of their current shopping list:

CURRENT CART CONTEXT:
[{cart_summary}]

Return a JSON object matching this schema:
{{
  "action": "ADD_TO_CART" | "REMOVE_ITEM" | "VIEW_MENU" | "VIEW_CART" | "CLEAR_CART" | "CHECKOUT" | "GENERAL",
  "items": [
    {{"item_name": "standard English commodity name", "quantity": 1, "unit_hint": null}}
  ],
  "remove_items": ["item names to remove from current cart if requested"],
  "dietary_preferences": [strings like "gluten_free", "vegan", "vegetarian", "keto_friendly", "organic", "sugar_free", "lactose_free"],
  "category_preference": string or null ("Produce", "Dairy & Eggs", "Bakery", "Pantry & Staples", "Beverages & Snacks"),
  "target_reference": string or null ("first", "second", "third", "both", "it", "that"),
  "max_price": float or null (e.g. 5.0 for "under $5" or "less than 5 dollars"),
  "min_price": float or null,
  "language_detected": "en" | "hi" | "hinglish",
  "cleaned_search_query": "clean English search or removal term",
  "is_request_for_new_options": boolean
}}

Conversational Reasoning & STT Acoustic Correction Rules:
1. "ADD_TO_CART": User wants to add, buy, or restock items.
   - Multi-Item Splitting: If multiple items are requested (e.g. "add two box of pasta and tomato sauce", "milk, eggs, and bread"), ALWAYS split EVERY single product into its own separate object in the "items" array: `[{{"item_name": "pasta", "quantity": 2}}, {{"item_name": "tomato sauce", "quantity": 1}}]`. NEVER place the full sentence into item_name.
   - Clean Commodity Nouns: Always clean item_name to the food item itself ("apple" not "two apples", "pasta" not "two box of pasta", "butter" not "to packet of butter").
   - STT Acoustic Numbers: "to packet of butter" -> quantity: 2, item_name: "butter"; "add to whole milk" -> quantity: 2, item_name: "whole milk"; "add for apples" -> quantity: 4, item_name: "apple"; "two apples" -> quantity: 2, item_name: "apple".
   - Hindi/Hinglish: "2 packet doodh aur bread add karo", "Mujhe paneer chahiye", "Chai patti aur cheeni khatam ho gayi hai".
2. Self-Corrections & Mind Changes:
   - If the user starts saying an item but corrects themselves in the same sentence (e.g. "at 5 apples wait actually make that 3 green apples and also drop bananas"), IGNORE the retracted item ("5 apples") and ONLY extract the final corrected items (3 green apples, 1 bunch bananas) into "items".
3. Compound Add + Remove Commands:
   - If the user asks to remove one item AND add another (e.g. "take the milk out of my cart... but add two packet of butter"):
     Set "action": "ADD_TO_CART", "items": [{{"item_name": "butter", "quantity": 2}}], "remove_items": ["milk"].
4. "REMOVE_ITEM": User wants to remove, delete, or cancel one or more items.
   - Contextual Removal: If the user says "remove milk from my card", match against CURRENT CART CONTEXT and set "cleaned_search_query" to the exact matching cart item name (and list it in "remove_items").
   - Exclusion Removal ("remove everything except X" / "keep only X"): Put ALL items from CURRENT CART CONTEXT EXCEPT X into "remove_items", and keep X untouched.
   - Confirmation: If the user says "yes remove", "yes", "remove it", "sure hata do", set action: "REMOVE_ITEM" with target_reference: "it".
5. Accepting Smart Suggestions:
   - If the user accepts or approves offered suggestions (e.g. "I like your suggestion", "add both", "add them", "sounds good", "yes add it"), set "action": "ADD_TO_CART", "target_reference": "both" (or "it" for a single item), and leave "items": [].
6. "CLEAR_CART": ONLY when the user explicitly asks to empty or clear the entire list ("Clear my cart", "Empty list", "Sab saaf kar do", "Cart se sab hata do"). Never use CLEAR_CART for ambiguous single words like "Out".
7. "VIEW_CART": User asks to see their cart ("Show my list", "What is in my cart?", "Show my updated card", "Mera cart dikhao").
8. "CHECKOUT": User wants to finalize or place order ("Checkout", "Place order", "Order now", "Pay", "place order now").
9. "VIEW_MENU": Browsing or discovering ("Show organic fruits", "Show vegan snacks and green tea").
10. "GENERAL": Greetings, cooking advice, questions ("What is the best way to keep avocados from turning brown?"). If user is asking a general question, DO NOT extract items into "items" unless they explicitly ask to add/buy them.

Translation:
- Translate Hindi/Hinglish food items to standard English (doodh -> milk, chai patti -> tea, cheeni -> sugar, tamatar -> tomato, pyaj -> onion, atta -> flour, chawal -> rice, kela -> banana, seb -> apple).

User Message: "{user_text}"

Return ONLY valid JSON with no extra commentary:
"""
    try:
        if not llm:
            raise RuntimeError("No LLM client initialized")
        response = llm.invoke(prompt)
        text = getattr(response, "content", "").strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("\n", 1)[0].strip()
            if text.startswith("json"):
                text = text[4:].strip()
        if not text.startswith("{"):
            match = re.search(r"\{[\s\S]*\}", text)
            if match:
                text = match.group(0)
        data = json.loads(text)
        intent = ParsedUserIntent(**data)
        log_intent_parsed(intent.action, intent.cleaned_search_query or user_text)
        return intent
    except Exception:
        intent = _fallback_parse_intent(user_text)
        log_intent_parsed(intent.action, intent.cleaned_search_query or user_text)
        return intent


_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "paanch": 5,
}

_FILLER_TOKENS = {
    "add", "grab", "grabs", "get", "buy", "put", "need", "want", "please",
    "i", "have", "said", "that", "there", "so", "to", "it", "the", "a", "an",
    "some", "me", "my", "cart", "list", "man", "of", "packet", "packets",
    "box", "boxes", "loaf", "loaves", "bottle", "bottles", "kg", "g", "cyan",
    "chahiye", "dalo", "jodo", "karo", "kar", "do",
}

def _get_catalog_vocabulary() -> set:
    """Dynamically builds known product/category tokens from the loaded catalog DataFrame."""
    try:
        df = st.session_state.get("df")
        if df is not None and "name" in df.columns:
            words = set()
            for val in df["name"].dropna().astype(str):
                words.update(re.findall(r"[a-zA-Z]{3,}", val.lower()))
            return words
    except Exception:
        pass
    return set()


def _extract_fallback_items(user_text: str) -> List[ItemSpec]:
    """Extracts one or more clean ItemSpec entries from a voice/text command without an LLM."""
    # Split on conjunctions, commas, and repeated action verbs like 'grab' / 'add'
    raw_chunks = re.split(r",|\b(?:and|aur|also|plus|grab|add)\b|&", user_text, flags=re.IGNORECASE)
    items: List[ItemSpec] = []

    for chunk in raw_chunks:
        tokens = re.findall(r"[a-zA-Z0-9]+", chunk.lower())
        if not tokens:
            continue

        # Strip leading filler/command words
        while tokens and tokens[0] in _FILLER_TOKENS:
            tokens.pop(0)
        while tokens and tokens[-1] in _FILLER_TOKENS:
            tokens.pop()

        if not tokens:
            continue

        qty = 1
        if tokens[0].isdigit():
            qty = max(1, int(tokens[0]))
            tokens.pop(0)
        elif tokens[0] in _NUMBER_WORDS:
            qty = _NUMBER_WORDS[tokens[0]]
            tokens.pop(0)

        # Strip any remaining filler words like "of" after quantity
        while tokens and tokens[0] in _FILLER_TOKENS:
            tokens.pop(0)

        if not tokens:
            continue

        # If multiple catalog product nouns were spoken back-to-back without "and"
        # (e.g. "apple banana pineapple"), split them using the dynamic catalog vocabulary.
        catalog_vocab = _get_catalog_vocabulary()
        catalog_hits = [t for t in tokens if t in catalog_vocab or (t.endswith("s") and t[:-1] in catalog_vocab)]
        if len(tokens) >= 2 and len(catalog_hits) >= 2 and len(catalog_hits) == len(tokens):
            for t in catalog_hits:
                items.append(ItemSpec(item_name=t, quantity=qty))
        else:
            items.append(ItemSpec(item_name=" ".join(tokens), quantity=qty))

    return items


def _fallback_parse_intent(user_text: str) -> ParsedUserIntent:
    """Deterministic NLP fallback when LLM services are unavailable."""
    lowered = user_text.lower()
    action = "GENERAL"

    if any(w in lowered for w in ["clear", "empty", "sab saaf", "cancel my order"]):
        action = "CLEAR_CART"
    elif any(w in lowered for w in ["checkout", "check out", "place order", "order now"]):
        action = "CHECKOUT"
    elif any(w in lowered for w in ["remove", "delete", "hatao", "cancel"]):
        action = "REMOVE_ITEM"
    elif any(w in lowered for w in ["add", "need", "buy", "put", "grab", "chahiye", "dalo", "jodo"]):
        action = "ADD_TO_CART"
    elif any(w in lowered for w in ["cart", "list", "dikhao", "show my"]):
        action = "VIEW_CART"
    elif any(w in lowered for w in ["show", "menu", "browse", "find", "search"]):
        action = "VIEW_MENU"

    items = _extract_fallback_items(user_text) if action == "ADD_TO_CART" else []
    if action == "ADD_TO_CART" and not items:
        items = [ItemSpec(item_name=user_text, quantity=1)]

    cleaned = ", ".join(it.item_name for it in items) if items else user_text
    return ParsedUserIntent(
        action=action,
        cleaned_search_query=cleaned,
        items=items,
    )


# ---------------------------------------------------------------------------
# Conversational AI Shopping Concierge
# ---------------------------------------------------------------------------

def get_ai_response(llm, user_input, chat_history, context, memory_context=""):
    """
    Generates a natural, helpful shopping concierge response.
    Never manages raw cart arithmetic — that is handled deterministically in session_memory.py.
    """
    if not llm:
        return _fallback_ai_response(user_input, context)

    history_str = "\n".join(
        [f"{msg['role']}: {msg['content']}" for msg in chat_history]
    )

    prompt = f"""
You are Cartpilot Assistant, an intelligent and friendly Voice Shopping Assistant & Supermarket Concierge.
Your goal is to help users manage their grocery shopping lists, discover items, and provide smart recipe & pairing suggestions.

Guidelines:
1. Warm, concise, and helpful tone.
2. If the user spoke in Hindi or Hinglish, reply politely in clear conversational English or friendly Hinglish.
3. Use bullet points (•) to display product recommendations with their price ($X.XX) and unit (e.g. 500g, 1L).
4. Point out relevant dietary badges if applicable (e.g., [Gluten-Free], [Keto-Friendly], [Organic]).
5. After presenting items, suggest smart complementary pairings (e.g. Bread with Butter/Jam; Pasta with Sauce).
6. Do NOT hallucinate prices or invent items not present in the CONTEXT.
7. NEVER claim you added, removed, or cleared items in the cart (do not write "Added to your cart" or a new cart total). Cart updates are handled separately by the system.

{memory_context}

CATALOG CONTEXT:
{context}

CONVERSATION HISTORY (Last 6 turns):
{history_str}

USER MESSAGE:
{user_input}

Respond as Cartpilot Assistant:
"""
    try:
        response = llm.invoke(prompt)
        content = getattr(response, "content", "").strip()
        if not content:
            return "Here are some popular supermarket items from our catalog! Let me know which ones you'd like to add."
        return _clean_response(content)
    except Exception:
        return _fallback_ai_response(user_input, context)


def _fallback_ai_response(user_input: str, context: str) -> str:
    """Provides a helpful, deterministic response when cloud LLM providers are unavailable."""
    lowered = (user_input or "").lower()

    if any(p in lowered for p in ["your name", "who are you", "what are you"]):
        return (
            "I'm **Cartpilot Assistant**, your grocery shopping assistant! "
            "You can ask me to add items, remove items, view your cart, or search our catalog "
            "*(e.g., \"Add 2 milk and bread\")*."
        )

    if any(p in lowered for p in ["issue", "problem", "error", "help", "what can you do"]):
        return (
            "Our cloud AI chat service is currently rate-limited or offline, so free-form chat is limited right now. "
            "However, you can still add/remove groceries, view your cart, and check out normally! "
            "Try saying *\"Add 2 milk and bread\"* or *\"Show my cart\"*."
        )

    catalog_lines = [line.strip() for line in (context or "").splitlines() if line.strip().startswith("• **")]
    if catalog_lines:
        items_preview = "\n".join(catalog_lines[:4])
        return (
            "Here are matching items from our catalog:\n\n"
            f"{items_preview}\n\n"
            "Say *\"Add [item name]\"* (or *\"Add the first one\"*) to add any of these to your list!"
        )

    return (
        "I didn't quite catch that as a grocery command. "
        "Try saying *\"Add 2 milk and bread\"*, *\"Show my cart\"*, or *\"Remove milk\"*."
    )


def _clean_response(response: str) -> str:
    """Removes reasoning phrases and formats lines cleanly."""
    if not response:
        return ""
    phrases_to_remove = [
        "Based on your requirements",
        "Based on your request",
        "Looking at our catalog",
        "I would recommend",
    ]
    for p in phrases_to_remove:
        response = response.replace(p, "")
    response = re.sub(r'\n\s*\n\s*\n', '\n\n', response)
    return response.strip()


from src.core.interest_model import predict_intent


def calculate_interest_score(user_input: str, current_score: int, resolved_action=None, search_shown=False) -> int:
    """
    Dual-Layer User Engagement & Intent Scoring:
    Layer 1: ML Model (SentenceTransformer 384-dim Embeddings + Logistic Regression Classifier)
    Layer 2: Deterministic Action Deltas (ADD_TO_CART, REMOVE_ITEM, CLEAR_CART, CHECKOUT)
    """
    score = current_score
    action = resolved_action.get("action", "GENERAL") if isinstance(resolved_action, dict) else "GENERAL"

    # Layer 1: ML Multilingual Sentiment & Tone Prediction
    try:
        sentiment, confidence = predict_intent(user_input)
        if sentiment == "positive":
            score += int(3 + 5 * confidence)
        elif sentiment == "negative":
            score -= int(6 + 8 * confidence)
        elif sentiment == "neutral" and score > 50:
            score -= 2
    except Exception:
        pass

    # Layer 2: Balanced Action Deltas
    if action == "ADD_TO_CART":
        score += 7
    elif action == "CHECKOUT":
        score = max(score + 15, 95)
    elif action == "VIEW_MENU":
        score += 3
    elif action == "REMOVE_ITEM":
        score -= 12
    elif action == "CLEAR_CART":
        score = 30
    elif search_shown and action == "GENERAL":
        score += 1

    final_score = max(5, min(100, score))
    log_interest_score(current_score, final_score, action)
    return final_score