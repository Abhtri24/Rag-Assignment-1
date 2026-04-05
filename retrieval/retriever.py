# retrieval/retriever.py — Retrieves top-k relevant chunks for a query

from embeddings.embedder import embed_query


def retrieve(query: str, store, embedding_model: str, top_k: int) -> list[dict]:
    """
    Given a user query, embed it and search the vector store.

    Args:
        query: User's question string
        store: FAISSStore or ChromaStore instance
        embedding_model: HuggingFace model name (must match what was used to build store)
        top_k: Number of chunks to return

    Returns:
        List of top-k chunk dicts with text, source, and score
    """
    query_embedding = embed_query(query, embedding_model)
    results = store.search(query_embedding, top_k)
    print(f"[INFO] Retrieved {len(results)} chunks for query: '{query[:60]}...'")
    return results
