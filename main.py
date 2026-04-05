# main.py — Full RAG pipeline: ingest → chunk → embed → store → retrieve → answer
#
# Run this ONCE to build the vector store from your PDFs:
#   python main.py --build
#
# Run this to ask a question from CLI:
#   python main.py --query "What is a transistor?"
#
# Run this to compare both experiment configs:
#   python main.py --compare "What is a transistor?"

import argparse
import time
from config import CONFIG, EXPERIMENT_A, EXPERIMENT_B

from ingestion.loader import load_all_pdfs
from ingestion.chunker import chunk_documents
from embeddings.embedder import embed_texts
from vectorstores.faiss_store import FAISSStore
from vectorstores.chroma_store import ChromaStore
from retrieval.retriever import retrieve
from retrieval.prompt_builder import build_prompt
from llm.groq_llm import generate_answer


# ─── Helper: load the right vector store ────────────────────────────────────

def get_store(config: dict):
    """Return the correct store object based on config."""
    if config["vector_db"] == "faiss":
        return FAISSStore()
    elif config["vector_db"] == "chroma":
        return ChromaStore(persist_dir=config["chroma_persist_dir"])
    else:
        raise ValueError(f"Unknown vector_db: {config['vector_db']}")


# ─── Step 1: Build the vector store from PDFs ────────────────────────────────

def build_index(config: dict = CONFIG):
    """Ingest PDFs, chunk, embed, and store in the vector DB."""
    print("\n=== BUILDING INDEX ===")

    # Load PDFs
    documents = load_all_pdfs(config["data_dir"])
    if not documents:
        print("[ERROR] No documents to index. Add PDFs to the data/ folder.")
        return

    # Chunk
    chunks = chunk_documents(documents, config["chunk_size"], config["chunk_overlap"])

    # Embed
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts, config["embedding_model"])

    # Store
    store = get_store(config)
    store.build(embeddings, chunks)

    # Save (FAISS needs explicit save; Chroma auto-persists)
    if config["vector_db"] == "faiss":
        store.save(config["faiss_index_path"])

    print("\n[SUCCESS] Index built and saved.")
    return store


# ─── Step 2: Load existing index ─────────────────────────────────────────────

def load_index(config: dict = CONFIG):
    """Load a previously built index from disk."""
    store = get_store(config)
    if config["vector_db"] == "faiss":
        store.load(config["faiss_index_path"])
    else:
        store.load()
    return store


# ─── Step 3: Run a single query ──────────────────────────────────────────────

def run_query(query: str, store, config: dict = CONFIG) -> dict:
    """
    Full RAG pipeline for one query.
    Returns dict with answer, chunks, and timing info.
    """
    t0 = time.time()

    # Retrieve relevant chunks
    chunks = retrieve(query, store, config["embedding_model"], config["top_k"])

    # Build prompt
    prompt = build_prompt(query, chunks)

    # Generate answer
    answer = generate_answer(prompt, config["llm_model"], config.get("groq_api_key", ""))

    elapsed = time.time() - t0

    return {
        "query": query,
        "answer": answer,
        "chunks": chunks,
        "config": {
            "embedding_model": config["embedding_model"],
            "vector_db": config["vector_db"],
            "llm_model": config["llm_model"],
            "chunk_size": config["chunk_size"],
            "top_k": config["top_k"],
        },
        "elapsed_sec": round(elapsed, 2),
    }


# ─── Comparison mode ─────────────────────────────────────────────────────────

def compare_configs(query: str):
    """Run the same query with both experiment configs and print side-by-side."""
    print(f"\n{'='*60}")
    print(f"COMPARING CONFIGS FOR: '{query}'")
    print('='*60)

    for label, config in [("Config A (MiniLM + FAISS + LLaMA)", EXPERIMENT_A),
                           ("Config B (BGE + Chroma + Gemma)", EXPERIMENT_B)]:
        print(f"\n--- {label} ---")
        try:
            store = load_index(config)
            result = run_query(query, store, config)
            print(f"Answer: {result['answer']}")
            print(f"Time:   {result['elapsed_sec']}s")
            print(f"Chunks retrieved: {len(result['chunks'])}")
        except Exception as e:
            print(f"[ERROR] {e}")


# ─── CLI entry point ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Technical Assistant")
    parser.add_argument("--build",   action="store_true", help="Build vector index from PDFs")
    parser.add_argument("--query",   type=str, help="Ask a question via CLI")
    parser.add_argument("--compare", type=str, help="Compare both configs on a query")
    args = parser.parse_args()

    if args.build:
        build_index(CONFIG)

    elif args.query:
        store = load_index(CONFIG)
        result = run_query(args.query, store, CONFIG)
        print(f"\nQuestion: {result['query']}")
        print(f"Answer:   {result['answer']}")
        print(f"\nRetrieved Chunks:")
        for i, chunk in enumerate(result['chunks']):
            print(f"  [{i+1}] (score={chunk['score']:.3f}) {chunk['text'][:120]}...")

    elif args.compare:
        compare_configs(args.compare)

    else:
        print("Usage:")
        print("  python main.py --build")
        print("  python main.py --query 'What is a transistor?'")
        print("  python main.py --compare 'How does PWM work?'")
