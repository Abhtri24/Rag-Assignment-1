# app/streamlit_app.py — Streamlit UI for the RAG system
#
# Run with: streamlit run app/streamlit_app.py

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
from config import CONFIG
from main import build_index, load_index, run_query

# ─── Page setup ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Technical Assistant",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ RAG-Based Technical & Course Assistant")
st.markdown("*Electronics & Programming Knowledge Base*")
st.divider()

# ─── Sidebar: Configuration ───────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    groq_api_key = st.text_input("Groq API Key", type="password",
                                  value=os.environ.get("GROQ_API_KEY", ""),
                                  help="Get free key at console.groq.com")

    embedding_model = st.selectbox(
        "Embedding Model",
        ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en"],
        help="MiniLM = faster; BGE = slightly better quality"
    )

    vector_db = st.selectbox(
        "Vector Database",
        ["faiss", "chroma"],
        help="FAISS = in-memory; Chroma = persistent"
    )

    llm_model = st.selectbox(
        "LLM Model",
        ["llama-3.1-8b-instant", "openai/gpt-oss-20b", "llama-3.1-8b-instant"],
        help="All hosted free on Groq"
    )

    top_k = st.slider("Top-K Chunks", min_value=1, max_value=10, value=3)

    chunk_size = st.select_slider(
        "Chunk Size",
        options=[500, 1000],
        value=500,
        help="500 = Config A, 1000 = Config B"
    )
    chunk_overlap = 50 if chunk_size == 500 else 100

    st.divider()

    # Build index button
    if st.button("🔨 Build / Rebuild Index", use_container_width=True):
        config = {
            **CONFIG,
            "embedding_model": embedding_model,
            "vector_db": vector_db,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "groq_api_key": groq_api_key,
        }
        with st.spinner("Building index from PDFs in data/ folder..."):
            build_index(config)
        st.success("Index built! Ready to query.")

    st.markdown("---")
    st.markdown("📁 Add your PDFs to the `data/` folder before building.")

# ─── Active config ────────────────────────────────────────────────────────────
active_config = {
    **CONFIG,
    "embedding_model": embedding_model,
    "vector_db": vector_db,
    "llm_model": llm_model,
    "top_k": top_k,
    "chunk_size": chunk_size,
    "chunk_overlap": chunk_overlap,
    "groq_api_key": groq_api_key,
}

# ─── Main: Query input ────────────────────────────────────────────────────────
col1, col2 = st.columns([3, 1])
with col1:
    query = st.text_input("💬 Ask a question", placeholder="e.g. What is a transistor? How does PWM work?")
with col2:
    ask_btn = st.button("Ask", use_container_width=True, type="primary")

# ─── Example queries ──────────────────────────────────────────────────────────
st.markdown("**Example queries:**")
examples = [
    "What is a transistor?",
    "Explain how PWM (Pulse Width Modulation) works.",
    "What is the difference between stack and heap memory?",
    "How does a microcontroller differ from a microprocessor?",
    "Explain binary search algorithm.",
]
cols = st.columns(len(examples))
for i, ex in enumerate(examples):
    if cols[i].button(ex[:30] + "...", key=f"ex_{i}"):
        query = ex
        ask_btn = True

st.divider()

# ─── Answer section ───────────────────────────────────────────────────────────
if ask_btn and query:
    if not groq_api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    else:
        with st.spinner("Retrieving and generating answer..."):
            try:
                store = load_index(active_config)
                result = run_query(query, store, active_config)

                # Show config used
                st.markdown(f"*Config: `{embedding_model}` + `{vector_db}` + `{llm_model}` | chunks={chunk_size} | top_k={top_k}*")

                # Answer
                st.subheader("🤖 Answer")
                st.success(result["answer"])
                st.caption(f"⏱ Response time: {result['elapsed_sec']}s")

                # Retrieved chunks
                st.subheader("📄 Retrieved Chunks")
                for i, chunk in enumerate(result["chunks"]):
                    with st.expander(f"Chunk {i+1} | Source: {chunk['source']} | Score: {chunk['score']:.3f}"):
                        st.text(chunk["text"])

            except FileNotFoundError:
                st.error("Index not found. Click **Build / Rebuild Index** in the sidebar first.")
            except Exception as e:
                st.error(f"Error: {e}")
