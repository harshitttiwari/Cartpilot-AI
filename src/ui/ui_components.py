# ui_components.py
import re
import pandas as pd
import streamlit as st
import time
from datetime import datetime
from src.core.bot_logic import get_ai_response, calculate_interest_score, parse_intent_with_llm
from src.ui.voice_component import render_voice_controller, render_tts_speaker
from src.database.database import DATA_FILE_PATH
from src.core.log import log_embedding_generated, log_vector_search, log_voice_command
from src.core.session_memory import (
    build_memory_context,
    build_order_confirmation_message,
    extract_allergen_restrictions,
    initialize_session_memory,
    record_turn,
    register_shown_items,
    sync_shown_items_from_response,
    update_state_from_user_message,
    add_item_to_cart,
    remove_item_from_cart,
    get_cart_by_aisles,
    get_cart_total,
    get_cart_items_count,
    clear_cart,
)

CART_MUTATING_ACTIONS = {"ADD_TO_CART", "REMOVE_ITEM", "CLEAR_CART", "VIEW_CART", "CHECKOUT"}
RELEVANCE_THRESHOLD = 0.28


# ----------------- Context Building Helpers -----------------

def _build_enhanced_context(user_query, search_results, parsed_intent=None):
    """Build readable grocery catalog context for the LLM from database search results."""
    if not search_results or not search_results.get("metadatas") or not search_results["metadatas"][0]:
        return "No matching products found in the grocery catalog."

    dietary_restrictions = extract_allergen_restrictions(user_query)
    category_pref = parsed_intent.category_preference if parsed_intent else None
    
    items = search_results["metadatas"][0]
    if not items:
        return "No suitable grocery items found."

    categorized = {}
    for item in items:
        cat = item.get("category", "General Grocery")
        if cat not in categorized:
            categorized[cat] = []
        categorized[cat].append(item)

    context = "Available Supermarket Items Matching Request:\n\n"
    for category, item_list in categorized.items():
        context += f"**{category.upper()}:**\n"
        for item in item_list:
            price = f"${float(item.get('price', 0.0)):.2f}"
            unit = item.get("unit", "")
            unit_display = f" ({unit})" if unit else ""
            diet = item.get("dietary_tags", "standard") or "standard"

            context += f"• **{item.get('name', 'N/A')}**{unit_display} – {price}\n"
            context += f"  • Category: {item.get('category', 'N/A')}\n"
            context += f"  • Dietary: [{diet}]\n"
            if item.get("description"):
                context += f"  • Info: {item.get('description')}\n"
            context += "\n"

    return context


# ----------------- UI Rendering -----------------

def render_chat_interface(container):
    with container:
        initialize_session_memory()

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        if not st.session_state.chat_history:
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": "Welcome to Cartpilot. Tell me what you need for your kitchen today — for example, *\"Add 2 milk and sourdough bread\"*.",
            })

        if "interest_score" not in st.session_state:
            st.session_state.interest_score = 50

        if "interest_history" not in st.session_state:
            st.session_state.interest_history = [50]

        if "query_log" not in st.session_state:
            st.session_state.query_log = []

        # 1. Voice Controller Bar (Auto-Stop Groq Whisper Mic + Language + Read Aloud)
        voice_prompt = render_voice_controller()

        # 2. Scrollable Chat History Container
        chat_history_container = st.container(height=440)
        with chat_history_container:
            for msg in st.session_state.chat_history[-50:]:
                with st.chat_message(msg["role"]):
                    role_marker = f"<span class='role-marker-{msg['role']}' style='display:none'></span>"
                    st.markdown(role_marker + msg["content"], unsafe_allow_html=True)

        # Quick-tap starter prompts
        q1, q2, q3 = st.columns(3)
        quick_prompt = None
        if q1.button("Add milk & bread", width="stretch", key="qp_milk_bread"):
            quick_prompt = "Add 2 milk and bread"
        if q2.button("Organic fruits", width="stretch", key="qp_fruits"):
            quick_prompt = "Show organic fruits"
        if q3.button("View basket", width="stretch", key="qp_cart"):
            quick_prompt = "Show my cart"

        # 3. Chat Input Box
        text_prompt = st.chat_input("Type or click Speak Command above...")
        if prompt := (voice_prompt or quick_prompt or text_prompt):
            lang = st.session_state.get("selected_voice_lang", "en-IN")
            log_voice_command(lang, prompt)
            record_turn("user", prompt)
            st.session_state.chat_history.append({"role": "user", "content": prompt})

            with st.spinner("Processing command..."):
                start = time.time()
                current_cart = st.session_state.session_memory.get("order", {}).get("selected_items", [])
                parsed_intent = parse_intent_with_llm(st.session_state.llm, prompt, current_cart_items=current_cart)
                action_type = parsed_intent.action
                
                # Check for state mutation (View Cart, Clear Cart, Remove, Ordinal/Pronoun Add)
                resolved_action = update_state_from_user_message(prompt, parsed_intent=parsed_intent)
                
                top_match = "N/A"
                match_score = 1.0
                search_results = None

                # Handle Multi-Item Voice Addition & Compound Add/Remove
                if action_type == "ADD_TO_CART" and not resolved_action.get("cart_changed"):
                    # Process any simultaneous removals first
                    removed_summaries = []
                    if parsed_intent and parsed_intent.remove_items:
                        for rem_target in parsed_intent.remove_items:
                            rem_res = remove_item_from_cart(rem_target)
                            if rem_res:
                                removed_summaries.append(rem_res["name"])

                    items_to_add = parsed_intent.items
                    if not items_to_add and not removed_summaries:
                        # Single query fallback
                        items_to_add = [{"item_name": parsed_intent.cleaned_search_query or prompt, "quantity": 1}]

                    added_summaries = []
                    missing_items = []
                    all_suggestions = []

                    for it in items_to_add:
                        item_name = it.item_name if hasattr(it, "item_name") else it.get("item_name", "")
                        qty = it.quantity if hasattr(it, "quantity") else it.get("quantity", 1)
                        if not item_name or not item_name.strip():
                            continue
                        
                        s_results = _hybrid_search(item_name, top_k=3, parsed_intent=parsed_intent)
                        if s_results and s_results.get("metadatas") and s_results["metadatas"][0]:
                            best_match = s_results["metadatas"][0][0]
                            dist = s_results["distances"][0][0] if s_results.get("distances") else 1.0
                            
                            # Check token / keyword presence in product name or category
                            q_words = set(re.findall(r"\b\w{3,}\b", item_name.lower()))
                            prod_words = set(re.findall(r"\b\w{3,}\b", f"{best_match.get('name', '')} {best_match.get('category', '')}".lower()))
                            # Also check singular/plural prefix matching (e.g. apple in apples)
                            has_direct_match = any(
                                any(qw in pw or pw in qw for pw in prod_words)
                                for qw in q_words
                            ) if q_words else False

                            # Accept if direct keyword match exists OR semantic distance is very confident (dist <= 0.45)
                            if has_direct_match or dist <= 0.45:
                                res = add_item_to_cart(best_match, quantity=qty)
                                added_summaries.append(f"**{qty}x {best_match['name']}** ({best_match.get('unit', '')})")
                                all_suggestions.extend(res.get("smart_suggestions", []))
                                register_shown_items(s_results["metadatas"][0])
                            else:
                                missing_items.append(item_name)
                        else:
                            missing_items.append(item_name)

                    total = get_cart_total()
                    total_count = get_cart_items_count()
                    parts = []

                    if removed_summaries:
                        rem_str = ", ".join(f"**{r}**" for r in removed_summaries)
                        parts.append(f"🗑️ Removed {rem_str} from your shopping list.")

                    if added_summaries:
                        items_str = ", ".join(added_summaries)
                        parts.append(f"🛒 Added {items_str} to your shopping list! (Subtotal: **\\${total:.2f}**)")
                        top_match = added_summaries[0]
                    
                    if missing_items:
                        miss_str = ", ".join(f"**{m}**" for m in missing_items)
                        parts.append(f"ℹ️ Currently, {miss_str} is not available in our store catalog.")

                    if parts:
                        response = "\n\n".join(parts)
                        
                        # If user also said "and checkout" / "place order", finalize immediately!
                        if any(w in prompt.lower() for w in ["checkout", "check out", "place order", "order now", "order kar do", "final order"]):
                            response += f"\n\n🎉 **Order Placed Successfully!**\n\nYour shopping list of **{total_count} items** totaling **\\${total:.2f}** has been confirmed for delivery."
                            clear_cart()
                        elif all_suggestions:
                            # Unique suggestions
                            seen_sug = set()
                            unique_sug = []
                            for s in all_suggestions:
                                if s["product_id"] not in seen_sug:
                                    seen_sug.add(s["product_id"])
                                    unique_sug.append(s)
                            
                            # Update active smart suggestion memory so 'add both' matches screen
                            st.session_state.session_memory["order"]["last_suggested_items"] = unique_sug[:2]
                            
                            sug_items = [f"**{s['name']}** (\\${s['price']:.2f})" for s in unique_sug[:2]]
                            sug_text = " or ".join(sug_items)
                            response += f"\n\n💡 **Smart Suggestion**: Shoppers frequently also add {sug_text}. Say *\"add both\"* or *\"add it\"* to include them!"
                    else:
                        response = f"I searched the catalog for '{prompt}' but couldn't locate matching items. Try asking for basic essentials like milk, bread, eggs, apples, or snacks."

                elif resolved_action.get("confirmation_override"):
                    response = resolved_action["confirmation_override"]
                    top_match = action_type

                elif action_type == "VIEW_MENU" or action_type == "GENERAL":
                    search_prompt = parsed_intent.cleaned_search_query or prompt
                    search_results = _hybrid_search(search_prompt, top_k=4, parsed_intent=parsed_intent)
                    top_relevance = 0.0
                    if search_results and search_results.get("metadatas") and search_results["metadatas"][0]:
                        top_relevance = 1 - search_results["distances"][0][0]
                        register_shown_items(search_results["metadatas"][0])
                        top_match = search_results["metadatas"][0][0].get("name", "Item")
                        match_score = top_relevance

                    context = _build_enhanced_context(prompt, search_results, parsed_intent=parsed_intent)
                    memory_context = build_memory_context()
                    recent_history = st.session_state.chat_history[-6:]
                    response = get_ai_response(
                        st.session_state.llm,
                        prompt,
                        recent_history,
                        context,
                        memory_context,
                    )
                    # Sync mentioned items so "add the second one" matches the displayed menu!
                    sync_shown_items_from_response(response)
                else:
                    response = "I've updated your shopping list."

                duration = time.time() - start

                st.session_state.interest_score = calculate_interest_score(
                    prompt,
                    st.session_state.interest_score,
                    resolved_action=resolved_action,
                    search_shown=bool(search_results),
                )

            # Record turn in Hybrid Buffer Window (K = 6)
            record_turn("assistant", response)
            st.session_state.chat_history.append({"role": "assistant", "content": response})
            st.session_state.interest_history.append(st.session_state.interest_score)
            
            # Queue TTS to speak *after* st.rerun() so the iframe isn't destroyed mid-speech
            st.session_state.pending_tts_text = response

            st.session_state.query_log.append({
                "timestamp": datetime.now().strftime("%H:%M:%S"),
                "user_query": prompt,
                "top_match": top_match,
                "match_score": match_score,
                "duration_ms": round(duration * 1000, 2),
                "action": action_type,
            })

            st.rerun()

        # Speak queued reply after rerun completes
        if pending_tts := st.session_state.pop("pending_tts_text", None):
            render_tts_speaker(pending_tts)


# ----------------- Hybrid Search -----------------

def _hybrid_search(prompt, top_k=10, parsed_intent=None):
    category_pref = (
        parsed_intent.category_preference.lower()
        if (parsed_intent and parsed_intent.category_preference)
        else None
    )

    has_price_filter = bool(
        parsed_intent and (parsed_intent.max_price is not None or parsed_intent.min_price is not None)
    )
    fetch_k = max(top_k * 5, 50) if has_price_filter else top_k

    log_embedding_generated(prompt, dim=384)
    query_embedding = st.session_state.embedder.encode(
        [prompt], show_progress_bar=False
    ).tolist()
    vector_results = st.session_state.collection.query(
        query_embeddings=query_embedding,
        n_results=fetch_k,
        include=["metadatas", "distances"],
    )

    # Expand singular/plural search tokens for BM25 (e.g. 'egg' -> 'eggs', 'apples' -> 'apple')
    search_tokens = []
    for tok in prompt.lower().split():
        clean_tok = re.sub(r"[^\w]", "", tok)
        if clean_tok:
            search_tokens.append(clean_tok)
            if clean_tok.endswith("s") and len(clean_tok) > 3:
                search_tokens.append(clean_tok[:-1])
            else:
                search_tokens.append(clean_tok + "s")

    bm25_scores = st.session_state.bm25.get_scores(search_tokens if search_tokens else prompt.lower().split())
    bm25_ranked = sorted(enumerate(bm25_scores), key=lambda item: item[1], reverse=True)[:fetch_k]

    combined = {}
    vector_metadatas = vector_results.get("metadatas", [[]])[0]
    vector_distances = vector_results.get("distances", [[]])[0]
    for index, metadata in enumerate(vector_metadatas):
        if not metadata:
            continue
        score = 1 - vector_distances[index]
        if category_pref and category_pref in (metadata.get("category") or "").lower():
            score += 0.15
        combined[metadata["product_id"]] = {"metadata": metadata, "score": score * 0.70}

    max_bm25 = max((score for _, score in bm25_ranked), default=0) or 1
    for index, score in bm25_ranked:
        metadata = st.session_state.records[index]
        product_id = metadata.get("product_id")
        bm25_score = score / max_bm25
        if category_pref and category_pref in (metadata.get("category") or "").lower():
            bm25_score += 0.15
        if product_id in combined:
            combined[product_id]["score"] += bm25_score * 0.30
        else:
            combined[product_id] = {"metadata": metadata, "score": bm25_score * 0.30}

    ranked_items = sorted(combined.values(), key=lambda item: item["score"], reverse=True)
    
    # 3. Dynamic Price Range Filtering ("under $5", "below 10 dollars")
    if parsed_intent and parsed_intent.max_price is not None:
        ranked_items = [it for it in ranked_items if float(it["metadata"].get("price", 0.0)) <= parsed_intent.max_price]
    if parsed_intent and parsed_intent.min_price is not None:
        ranked_items = [it for it in ranked_items if float(it["metadata"].get("price", 0.0)) >= parsed_intent.min_price]

    ranked_items = ranked_items[:top_k]
    top_score = ranked_items[0]["score"] if ranked_items else 0.0
    log_vector_search(prompt, len(ranked_items), top_score)

    return {
        "metadatas": [[item["metadata"] for item in ranked_items]],
        "distances": [[max(0.0, min(1.0, 1 - item["score"])) for item in ranked_items]],
    }


# ----------------- Analytics & Live Shopping Cart Sidebar -----------------

def _render_sparkline_svg(history: list) -> str:
    """Generates a sleek, ultra-compact inline SVG sparkline."""
    if len(history) < 2:
        return ""
    recent = history[-15:]
    min_v, max_v = min(recent), max(recent)
    v_range = (max_v - min_v) if max_v > min_v else 1
    width, height = 240, 30
    points = []
    for i, val in enumerate(recent):
        x = int(i * (width / max(1, len(recent) - 1)))
        y = int(height - ((val - min_v) / v_range) * (height - 6) - 3)
        points.append(f"{x},{y}")
    pts_str = " ".join(points)
    is_dark = st.session_state.get("dark_mode", False)
    box_bg = "#212723" if is_dark else "#FAF7F2"
    box_border = "#2A312D" if is_dark else "#EBE4DA"
    lbl_color = "#9AA39C" if is_dark else "#7A7368"
    green_color = "#5EB079" if is_dark else "#2E6F40"
    return f"""
    <div style="margin-top:6px; background:{box_bg}; border:1px solid {box_border}; border-radius:8px; padding:6px 10px;">
        <div style="display:flex; justify-content:space-between; font-size:0.72rem; color:{lbl_color}; margin-bottom:3px;">
            <span>Session trend</span><span style="font-variant-numeric:tabular-nums; font-weight:600; color:{green_color};">{recent[-1]}%</span>
        </div>
        <svg viewBox="0 0 {width} {height}" style="width:100%; height:28px; overflow:visible;">
            <polyline fill="none" stroke="{green_color}" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" points="{pts_str}" />
        </svg>
    </div>
    """


def render_analytics_sidebar(container):
    initialize_session_memory()
    total = get_cart_total()
    total_count = get_cart_items_count()
    aisles = get_cart_by_aisles()

    is_dark = st.session_state.get("dark_mode", False)
    ink = "#F3F1EC" if is_dark else "#1F1D1A"
    body_ink = "#DDD9D0" if is_dark else "#2D2A26"
    muted_ink = "#9AA39C" if is_dark else "#7A7368"
    accent = "#D96B43" if is_dark else "#C85A32"
    green = "#5EB079" if is_dark else "#2E6F40"
    pill_bg = "rgba(94,176,121,0.14)" if is_dark else "#EAF3EC"
    pill_border = "rgba(94,176,121,0.35)" if is_dark else "#CDE2D2"
    dash_border = "#2A312D" if is_dark else "#EFE9DF"
    tag_bg = "#271E1A" if is_dark else "#FDF3EE"
    tag_border = "#5A382A" if is_dark else "#F2D7CA"
    lat_bg = "#212723" if is_dark else "#FAF7F2"
    lat_border = "#2A312D" if is_dark else "#E6DFD5"
    score_lbl = "#C8C5BE" if is_dark else "#4A463F"

    # 1. Market Basket Receipt Card
    st.markdown(
        f"""
        <div style="font-size:0.98rem; font-weight:700; color:{ink}; margin-bottom:8px; display:flex; justify-content:space-between; align-items:center;">
            <span>Market Basket</span>
            <span style="font-size:0.78rem; color:{green}; background:{pill_bg}; border:1px solid {pill_border}; padding:2px 10px; border-radius:999px; font-variant-numeric:tabular-nums;">{total_count} items · ${total:.2f}</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.container(border=True):
        if total_count == 0:
            st.markdown(
                f"<div style='padding:12px 4px; color:{muted_ink}; font-size:0.86rem; line-height:1.5;'>"
                "Your basket is empty. Use <b>Speak Command</b> or type an item to begin your order."
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            for aisle, items in aisles.items():
                st.markdown(
                    f"<div style='font-size:0.68rem; font-weight:700; letter-spacing:0.07em; color:{accent}; margin-top:8px; margin-bottom:3px;'>{aisle.upper()}</div>",
                    unsafe_allow_html=True,
                )
                for it in items:
                    st.markdown(
                        f"""
                        <div style="display:flex; justify-content:space-between; align-items:flex-start; font-size:0.83rem; padding:4px 0; color:{body_ink}; gap:8px; border-bottom:1px dashed {dash_border};">
                            <div style="line-height:1.35;"><b>{it['quantity']}×</b> {it['name']} <span style="color:{muted_ink}; font-size:0.74rem;">({it['unit']})</span></div>
                            <div style="font-weight:600; color:{ink}; white-space:nowrap; font-variant-numeric:tabular-nums;">${it['subtotal']:.2f}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

            st.markdown("<div style='margin-top:10px;'></div>", unsafe_allow_html=True)
            bcol1, bcol2 = st.columns(2)
            with bcol1:
                if st.button("Clear", width="stretch", key="sb_clear_cart_btn"):
                    clear_cart()
                    st.rerun()
            with bcol2:
                if st.button("Checkout", type="primary", width="stretch", key="sb_checkout_cart_btn"):
                    confirm_msg = build_order_confirmation_message("CHECKOUT")
                    st.session_state.chat_history.append({"role": "assistant", "content": confirm_msg})
                    clear_cart()
                    st.balloons()
                    st.success(f"Order confirmed · ${total:.2f}")
                    st.rerun()

    # 2. Sentiment & Intent Score Card
    with st.expander("Sentiment & Intent", expanded=True):
        if st.session_state.query_log:
            latest = st.session_state.query_log[-1]
            q_text = latest['user_query']
            act = latest.get('action', 'N/A')
            lat = latest.get('duration_ms', 0)
            st.markdown(
                f"""
                <div style="font-size:0.8rem; margin-bottom:8px; line-height:1.35;">
                    <div style="color:{ink}; font-weight:500; word-break:break-word;">"{q_text}"</div>
                    <div style="display:flex; gap:6px; margin-top:5px;">
                        <span style="background:{tag_bg}; color:{accent}; border:1px solid {tag_border}; font-size:0.68rem; padding:1px 7px; border-radius:4px; font-weight:600;">{act}</span>
                        <span style="background:{lat_bg}; color:{muted_ink}; border:1px solid {lat_border}; font-size:0.68rem; padding:1px 7px; border-radius:4px; font-variant-numeric:tabular-nums;">{lat} ms</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        score = st.session_state.interest_score
        st.markdown(
            f"""
            <div style="display:flex; justify-content:space-between; align-items:center; font-size:0.8rem; font-weight:600; color:{score_lbl}; margin-bottom:4px;">
                <span>Sentiment / Intent Score</span>
                <span style="color:{green}; font-weight:700; font-variant-numeric:tabular-nums;">{score}%</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.progress(max(0.0, min(1.0, score / 100.0)))

        if len(st.session_state.interest_history) > 1:
            st.markdown(_render_sparkline_svg(st.session_state.interest_history), unsafe_allow_html=True)