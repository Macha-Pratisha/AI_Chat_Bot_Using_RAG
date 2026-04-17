"""
app.py — Streamlit web UI for the RAG Document Q&A Bot.
Run with:  streamlit run src/app.py
"""

import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Allow imports from src/
sys.path.insert(0, str(Path(__file__).parent))
from query import Retriever, Generator, CHROMA_DIR, COLLECTION, TOP_K

load_dotenv()

# ─── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocQA — RAG Bot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Styling ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main {background: #0f1117;}
    .stTextInput>div>div>input {
        background: #1e2030; color: #cdd6f4; border-radius: 8px;
    }
    .stTextInput>div>div>input::placeholder {
        color: #89b4fa !important;
        opacity: 0.7 !important;
    }
    .answer-box {
        background: #1e2030; border-left: 4px solid #89b4fa;
        padding: 1rem 1.2rem; border-radius: 8px; margin-top: 0.5rem;
        color: #cdd6f4; white-space: pre-wrap; font-size: 0.96rem;
    }
    .chunk-box {
        background: #181825; border: 1px solid #313244;
        padding: 0.8rem; border-radius: 6px; margin-bottom: 0.5rem;
        font-size: 0.85rem; color: #a6adc8;
    }
    .source-tag {
        display: inline-block; background: #313244; color: #89b4fa;
        padding: 2px 8px; border-radius: 12px; font-size: 0.78rem;
        margin-bottom: 6px;
    }
    .score-tag {
        display: inline-block; background: #1e2030; color: #a6e3a1;
        padding: 2px 8px; border-radius: 12px; font-size: 0.78rem;
        margin-left: 6px;
    }
    h1, h2, h3 {color: #cdd6f4;}
</style>
""", unsafe_allow_html=True)

# ─── Sidebar ─────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    top_k = st.slider("Chunks to retrieve (top-k)", 1, 10, TOP_K)
    show_chunks = st.checkbox("Show retrieved chunks", value=True)
    st.divider()
    st.markdown("**Model:** `llama-3.1-8b-instant (Groq)`")
    st.markdown("**Embeddings:** `all-MiniLM-L6-v2`")
    st.markdown("**Vector DB:** ChromaDB (cosine similarity)")
    st.divider()
    st.caption("Built for Bookxpert AI Intern Assignment")

# ─── Load models (cached) ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading models …")
def load_models():
    retriever = Retriever(CHROMA_DIR, COLLECTION)
    generator = Generator()
    return retriever, generator

try:
    retriever, generator = load_models()
    models_ready = True
except FileNotFoundError as e:
    st.error(str(e))
    models_ready = False
except EnvironmentError as e:
    st.error(str(e))
    models_ready = False

# ─── Main UI ──────────────────────────────────────────────────────────────────
st.title("📚 Document Q&A Bot")
st.caption("Ask questions about your uploaded documents. Answers are grounded in the source material.")

if "history" not in st.session_state:
    st.session_state.history = []

# Example queries
with st.expander("💡 Example questions"):
    examples = [
        "What is RAG and how does it work?",
        "What are the main components of a vector database?",
        "How does sentence-transformers handle embeddings?",
        "What chunking strategies are commonly used?",
        "What is cosine similarity used for in retrieval?",
    ]
    for ex in examples:
        if st.button(ex, key=ex):
            st.session_state["prefill"] = ex
            st.rerun()

# Query input
prefill_value = st.session_state.get("prefill", "")
question = st.text_input(
    "Your question:",
    value=prefill_value,
    placeholder="Enter your question",
    key="question_input",
)

col1, col2 = st.columns([1, 5])
with col1:
    ask_btn = st.button("🔍 Ask", disabled=not models_ready, type="primary")
with col2:
    if not models_ready:
        st.warning("Run `python src/ingest.py` first, then set GROQ_API_KEY in .env")

if ask_btn and question.strip():
    with st.spinner("Retrieving and generating answer …"):
        try:
            st.write("🔄 Retrieving chunks...")
            chunks  = retriever.retrieve(question, top_k=top_k)
            st.write(f"✅ Retrieved {len(chunks)} chunks")
            
            st.write("🤖 Generating answer...")
            answer  = generator.generate(question, chunks)
            st.write(f"✅ Answer generated")
            
            st.session_state.history.insert(0, {
                "question": question, "answer": answer, "chunks": chunks
            })
            st.session_state["prefill"] = ""  # Clear after ask
            st.write("✅ Saved to history")
            st.rerun()
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            import traceback
            st.error(traceback.format_exc())

# ─── History ─────────────────────────────────────────────────────────────────
if len(st.session_state.history) > 0:
    st.markdown("---")
    st.markdown("## 📋 Query History")
    st.success(f"✅ Total queries: {len(st.session_state.history)}")

if st.session_state.history:
    for idx, item in enumerate(st.session_state.history):
        # Show newest questions first, but number from oldest to newest
        q_number = len(st.session_state.history) - idx
        with st.container(border=True):
            st.markdown(f"### ❓ Q{q_number}: {item['question']}")
            
            # Display answer prominently
            answer_text = item.get('answer', '')
            if answer_text:
                st.info(f"**Answer:**\n\n{answer_text}")
            else:
                st.warning(f"⚠️ No answer found for this question")
            
            if show_chunks and item.get("chunks"):
                with st.expander(f"📌 Retrieved Chunks ({len(item['chunks'])} results)"):
                    cols = st.columns(min(len(item["chunks"]), 3))
                    for i, chunk in enumerate(item["chunks"]):
                        col = cols[i % len(cols)]
                        m = chunk["metadata"]
                        with col:
                            st.markdown(
                                f"<div class='chunk-box'>"
                                f"<span class='source-tag'>📄 {m['filename']} · p.{m['page']}</span>"
                                f"<span class='score-tag'>sim {chunk['score']:.3f}</span>"
                                f"<hr style='margin: 8px 0;'>"
                                f"{chunk['document'][:250]}..."
                                f"</div>",
                                unsafe_allow_html=True,
                            )
