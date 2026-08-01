import streamlit as st
import pandas as pd
import json
import os
import sys

# Ensure root is in python path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

import config
from src.schemas import TravelPreferences
from src.rag.vector_store import VectorStore
from src.rag.evaluator import RAGEvaluator
from src.llm_factory import LLMFactory
from src.agents.orchestrator import MasterOrchestrator

# --- STREAMLIT PAGE CONFIG ---
st.set_page_config(
    page_title="Ceylon Explorer - RAG-Powered Sri Lanka Travel Concierge",
    page_icon="🇱🇰",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- SRI LANKAN WARM AESTHETICS ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #fdfbf7;
    }
    .hero-sri-lanka {
        background: linear-gradient(135deg, #78350f 0%, #b45309 40%, #c2410c 100%);
        padding: 36px 28px;
        border-radius: 20px;
        color: #ffffff;
        text-align: center;
        margin-bottom: 26px;
        box-shadow: 0 12px 30px rgba(180, 83, 9, 0.2);
        border: 2px solid #fef3c7;
    }
    .ayubowan-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.6rem;
        font-weight: 800;
        margin-bottom: 6px;
        color: #fef3c7;
    }
    .ayubowan-sub {
        font-size: 1.1rem;
        color: #fff7ed;
        font-weight: 500;
        max-width: 800px;
        margin: 0 auto;
    }
    .chat-bubble-user {
        background: #78350f;
        color: white;
        padding: 14px 18px;
        border-radius: 20px 20px 4px 20px;
        margin: 8px 0;
        max-width: 78%;
        float: right;
        clear: both;
        font-size: 0.98rem;
        box-shadow: 0 2px 8px rgba(120,53,15,0.15);
    }
    .chat-bubble-bot {
        background: #ffffff;
        color: #1c1917;
        padding: 14px 18px;
        border-radius: 20px 20px 20px 4px;
        margin: 8px 0;
        max-width: 78%;
        float: left;
        clear: both;
        font-size: 0.98rem;
        border: 1px solid #fed7aa;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
    }
    .rag-sources-bar {
        background: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 10px;
        padding: 10px 14px;
        color: #14532d;
        font-size: 0.85rem;
        margin-top: 6px;
        clear: both;
    }
    .cost-badge {
        background-color: #fef3c7;
        color: #92400e;
        padding: 6px 14px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 0.95rem;
        display: inline-block;
    }
    .tip-box-sri-lanka {
        background-color: #f0fdf4;
        border: 1px solid #bbf7d0;
        border-radius: 10px;
        padding: 14px 18px;
        color: #14532d;
        margin-top: 12px;
    }
    .hospitality-banner {
        background-color: #fff7ed;
        border: 1px solid #ffedd5;
        padding: 16px 20px;
        border-radius: 12px;
        color: #9a3412;
        font-weight: 600;
        margin-bottom: 20px;
    }
    .agent-card {
        background-color: #ffffff;
        border-left: 5px solid #b45309;
        border-radius: 12px;
        padding: 16px 20px;
        margin-bottom: 14px;
        border: 1px solid #feefc3;
    }
</style>
""", unsafe_allow_html=True)

# --- INITIALIZE CACHED VECTOR STORE ---
@st.cache_resource
def get_vector_store():
    return VectorStore(config.KNOWLEDGE_BASE_DIR)

vector_store = get_vector_store()

# --- SIDEBAR ---
st.sidebar.image("https://img.icons8.com/color/96/sri-lanka-map.png", width=75)
st.sidebar.title("🇱🇰 Ceylon Explorer")
st.sidebar.caption("Ayubowan! RAG-Grounded AI Concierge")

st.sidebar.markdown("---")
st.sidebar.subheader("✈️ Trip Planner Settings")
duration = st.sidebar.slider("Trip Duration (Days)", min_value=1, max_value=14, value=5)
budget_level = st.sidebar.selectbox("Budget Tier (in LKR / Rs.)", ["Budget", "Mid-Range", "Luxury"], index=1)
travelers_count = st.sidebar.number_input("Travelers Count", min_value=1, max_value=10, value=2)
travel_season = st.sidebar.selectbox(
    "Travel Season",
    ["November - April (South & West Coast Dry)", "May - September (East Coast & Cultural Dry)", "October - November (Inter-monsoon)"]
)
interests = st.sidebar.multiselect(
    "Interests & Highlights",
    ["Culture & UNESCO Temples", "Highland Scenic Train", "Wild Elephant & Leopard Safaris", "Southern Beaches", "Surfing & Marine Diving", "Authentic Rice & Curry"],
    default=["Culture & UNESCO Temples", "Highland Scenic Train", "Wild Elephant & Leopard Safaris"]
)

st.sidebar.markdown("---")
with st.sidebar.expander("⚙️ Provider & LLM Settings"):
    provider = st.radio("Model Provider", ["groq", "openrouter"], index=0)
    if provider == "groq":
        groq_key_input = st.text_input("Groq API Key", value=config.GROQ_API_KEY, type="password")
        openrouter_key_input = ""
    else:
        openrouter_key_input = st.text_input("OpenRouter API Key", value=config.OPENROUTER_API_KEY, type="password")
        groq_key_input = ""

# --- HERO BANNER ---
st.markdown("""
<div class="hero-sri-lanka">
    <div class="ayubowan-title">ආයුබෝවන් (Ayubowan)! 🇱🇰</div>
    <div class="ayubowan-sub">Welcome to Sri Lanka — your RAG-powered AI travel concierge is here! Ask questions, plan trips, and explore local knowledge — all grounded in verified Sri Lanka domain guides.</div>
</div>
""", unsafe_allow_html=True)

# --- MAIN NAVIGATION TABS ---
tab1, tab2, tab3, tab4 = st.tabs([
    "💬 Ask Your Ceylon Concierge (RAG Chat)",
    "🌴 Smart Itinerary Builder",
    "📚 RAG Knowledge Base & Evaluation",
    "⚡ Live Agent Network Feed"
])

# ==========================================
# TAB 1: RAG CHATBOT
# ==========================================
with tab1:
    st.subheader("💬 Ceylon Explorer Chat Concierge")
    st.caption("Powered by **RAG + LLM** — every response is grounded in verified local Sri Lanka travel knowledge. Ask in English or Sinhala!")

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": "🌴 **Ayubowan! Welcome to Ceylon Explorer!** 🇱🇰\n\nI'm your RAG-powered Sri Lanka travel concierge. Ask me anything about:\n\n- 🏛️ Sigiriya, Dambulla, Kandy, Anuradhapura\n- 🚂 Scenic train journeys & Nine Arches Bridge\n- 🐆 Yala leopard safaris & Udawalawe elephant tours\n- 🏖️ Mirissa whale watching & southern beaches\n- 💰 Travel budgets in Rs. (LKR)\n- 🌦️ Best travel seasons & monsoon guide\n\nWhat would you like to know? 🙏",
                "sources": []
            }
        ]

    # Display chat history
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"], avatar="🇱🇰" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])
            if msg.get("sources"):
                st.markdown(
                    "<div class='rag-sources-bar'>📚 <b>RAG Sources Cited</b>: " + " | ".join([f"📄 {s}" for s in msg["sources"]]) + "</div>",
                    unsafe_allow_html=True
                )

    # Chat Input
    user_input = st.chat_input("Ask me about Sri Lanka... (e.g. 'Sigiriya entrance fee and tips' or 'best beach in December')")

    if user_input:
        # 1. Add user message
        st.session_state.chat_messages.append({"role": "user", "content": user_input, "sources": []})
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        # 2. RAG Retrieval
        rag_results = vector_store.search(user_input, top_k=3)
        rag_context = "\n\n".join([f"[{r.source_file} | {r.title}]:\n{r.content}" for r in rag_results])
        cited_sources = list(set([r.source_file for r in rag_results]))

        # 3. LLM Chat Generation
        llm = LLMFactory(
            provider=provider,
            groq_api_key=groq_key_input,
            openrouter_api_key=openrouter_key_input
        )

        model_name = config.GROQ_MODELS["generator"] if provider == "groq" else config.OPENROUTER_MODELS["generator"]

        system_prompt = (
            "You are **Ceylon Explorer**, a warm and knowledgeable Sri Lanka travel concierge chatbot. "
            "You always greet with warmth and Sri Lankan hospitality ('Ayubowan!'). "
            "Answer questions ONLY based on the provided RAG knowledge base context below. "
            "Format responses clearly with bullet points and emojis. "
            "Always include Rs. (LKR) for cost estimates. "
            "If the context doesn't contain enough information, say so warmly and suggest visiting our full travel planner.\n\n"
            "===== VERIFIED LOCAL KNOWLEDGE BASE (RAG Retrieved Context) =====\n"
            f"{rag_context}\n"
            "===================================================================\n"
        )

        # Build conversation history for multi-turn
        history = [
            {"role": m["role"], "content": m["content"]}
            for m in st.session_state.chat_messages[-8:]  # last 8 turns for context window
            if m["role"] in ["user", "assistant"]
        ]

        with st.chat_message("assistant", avatar="🇱🇰"):
            with st.spinner("🍵 Consulting local Ceylon knowledge..."):
                bot_reply = llm.generate_chat(
                    model=model_name,
                    system_prompt=system_prompt,
                    messages=history,
                    temperature=0.7
                )
            st.markdown(bot_reply)
            if cited_sources:
                st.markdown(
                    "<div class='rag-sources-bar'>📚 <b>RAG Sources Cited</b>: " + " | ".join([f"📄 {s}" for s in cited_sources]) + "</div>",
                    unsafe_allow_html=True
                )

        # Save assistant message with sources
        st.session_state.chat_messages.append({
            "role": "assistant",
            "content": bot_reply,
            "sources": cited_sources
        })

    # Suggested questions
    st.markdown("---")
    st.caption("💡 **Quick Questions to Try:**")
    qcol1, qcol2, qcol3 = st.columns(3)
    with qcol1:
        if st.button("🏔️ Sigiriya climbing tips"):
            st.session_state["_prefill_chat"] = "What is the best time to climb Sigiriya and what is the entrance fee?"
            st.rerun()
    with qcol2:
        if st.button("🚂 Kandy to Ella train"):
            st.session_state["_prefill_chat"] = "How do I book the scenic train from Kandy to Ella?"
            st.rerun()
    with qcol3:
        if st.button("🐆 Yala safari details"):
            st.session_state["_prefill_chat"] = "When should I visit Yala for leopard sightings and what is the safari cost in Rs.?"
            st.rerun()

    # Handle quick question prefill
    if "_prefill_chat" in st.session_state:
        q = st.session_state.pop("_prefill_chat")
        rag_results = vector_store.search(q, top_k=3)
        rag_context = "\n\n".join([f"[{r.source_file} | {r.title}]:\n{r.content}" for r in rag_results])
        cited_sources = list(set([r.source_file for r in rag_results]))
        llm = LLMFactory(provider=provider, groq_api_key=groq_key_input, openrouter_api_key=openrouter_key_input)
        model_name = config.GROQ_MODELS["generator"] if provider == "groq" else config.OPENROUTER_MODELS["generator"]
        system_prompt = (
            "You are Ceylon Explorer, a warm Sri Lanka travel concierge. Answer based on RAG context:\n\n"
            f"{rag_context}"
        )
        history = [{"role": "user", "content": q}]
        bot_reply = llm.generate_chat(model=model_name, system_prompt=system_prompt, messages=history)
        st.session_state.chat_messages.append({"role": "user", "content": q, "sources": []})
        st.session_state.chat_messages.append({"role": "assistant", "content": bot_reply, "sources": cited_sources})
        st.rerun()


# ==========================================
# TAB 2: SMART ITINERARY BUILDER
# ==========================================
with tab2:
    st.markdown("""
    <div class="hospitality-banner">
        📚 <b>Grounded RAG Pipeline Active</b>: Our multi-agent system fetches verified facts from 21 local Sri Lanka travel guides before generating your personalized itinerary.
    </div>
    """, unsafe_allow_html=True)

    default_prompt = f"Plan a warm {duration}-day {budget_level.lower()} trip focusing on {', '.join(interests[:3])} with budget in Rs."
    user_prompt = st.text_area("Share your travel preferences or dream destinations in Sri Lanka:", value=default_prompt, height=90)

    if st.button("☕ Build My Ceylon Journey", type="primary", use_container_width=True):
        with st.spinner("☕ Fetching factual chunks from RAG Knowledge Base & running multi-agent synthesis..."):
            orchestrator = MasterOrchestrator(
                vector_store=vector_store,
                provider=provider,
                groq_key=groq_key_input,
                openrouter_key=openrouter_key_input
            )

            prefs = TravelPreferences(
                duration_days=duration,
                budget_level=budget_level,
                interests=interests,
                travel_season=travel_season,
                travelers_count=travelers_count
            )

            itinerary, msg_history = orchestrator.process_travel_request(prefs, user_prompt)
            st.session_state["active_itinerary"] = itinerary
            st.session_state["active_trace"] = msg_history

    if "active_itinerary" in st.session_state:
        itinerary = st.session_state["active_itinerary"]

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Trip Package", itinerary.trip_title[:24] + "...")
        m2.metric("Duration", f"{len(itinerary.days)} Days")
        m3.metric("Est. Total Budget (LKR)", f"Rs. {itinerary.estimated_total_cost_lkr:,.2f}")
        m4.metric("Quality Rating", f"⭐ {itinerary.critic_score}/10")

        st.info(f"**Journey Summary**: {itinerary.overview}")

        if itinerary.rag_sources_used:
            with st.expander("📚 Grounded Domain RAG Sources Used", expanded=True):
                for s in itinerary.rag_sources_used:
                    st.markdown(f"• 📄 `{s}`")

        if itinerary.critic_notes:
            with st.expander("🧐 Expert Verification Notes"):
                for note in itinerary.critic_notes:
                    st.write(f"• {note}")

        st.subheader("📅 Day-by-Day Experience")
        for day in itinerary.days:
            with st.container():
                st.markdown(f"### {day.title}")
                col_a, col_b = st.columns([3.2, 1.2])
                with col_a:
                    st.markdown(f"🌅 **Morning**: {day.morning_activity}")
                    st.markdown(f"☀️ **Afternoon**: {day.afternoon_activity}")
                    st.markdown(f"🌙 **Evening**: {day.evening_activity}")
                    st.markdown(f"🏨 **Stay Recommendation**: {day.accommodation_suggestion}")
                with col_b:
                    st.markdown(f"<div class='cost-badge'>Rs. {day.estimated_daily_cost_lkr:,.2f}</div>", unsafe_allow_html=True)
                    if day.travel_tips:
                        st.markdown(f"<div class='tip-box-sri-lanka'>💡 {day.travel_tips[0]}</div>", unsafe_allow_html=True)
                st.markdown("---")

# ==========================================
# TAB 3: RAG KNOWLEDGE BASE & EVALUATION
# ==========================================
with tab3:
    st.subheader("📚 Domain RAG System & Benchmark")
    c1, c2 = st.columns(2)
    with c1:
        st.metric("Ingested Domain Files", "21 Documents")
    with c2:
        st.metric("Indexed Chunks", f"{len(vector_store.chunks)} Chunks")

    st.markdown("---")
    st.subheader("🧪 5-Sample Query Retrieval Evaluation")
    evaluator = RAGEvaluator(vector_store)
    eval_results = evaluator.evaluate()
    eval_data = [{
        "ID": e.query_id,
        "Query": e.query_text,
        "Retrieved Docs": ", ".join(e.retrieved_docs),
        "Relevance": f"{int(e.relevance_score * 100)}%",
        "Comment": e.evaluation_comment
    } for e in eval_results]
    st.table(pd.DataFrame(eval_data))

    st.markdown("---")
    st.subheader("🔍 Interactive RAG Explorer")
    test_q = st.text_input("Test a query against the vector store:", value="Yala safari timing and leopard sightings")
    if test_q:
        for res in vector_store.search(test_q, top_k=4):
            with st.expander(f"📄 [{res.source_file}] {res.title} (Score: {res.score})"):
                st.write(res.content)

# ==========================================
# TAB 4: LIVE AGENT NETWORK FEED
# ==========================================
with tab4:
    st.subheader("⚡ Live Multi-Agent Communication Feed")
    if "active_trace" in st.session_state:
        for msg in st.session_state["active_trace"]:
            st.markdown(
                f"<div class='agent-card'><b>Step {msg.step}</b> | "
                f"<b style='color:#b45309;'>{msg.sender}</b> ➡️ "
                f"<b style='color:#c2410c;'>{msg.receiver}</b> "
                f"<span style='float:right;background:#fef3c7;color:#92400e;padding:3px 10px;border-radius:12px;font-weight:600;font-size:0.8rem;'>{msg.intent}</span><br>"
                f"<small style='color:#64748b;'>Time: {msg.timestamp}</small></div>",
                unsafe_allow_html=True
            )
            with st.expander(f"Inspect #{msg.message_id}"):
                st.json(msg.payload)
    else:
        st.info("Generate an itinerary in the 'Smart Itinerary Builder' tab to see the live agent feed.")
