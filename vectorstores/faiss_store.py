# vectorstores/faiss_store.py — FAISS-based vector store

import os
import pickle
import numpy as np
import faiss


class FAISSStore:
    """
    Wraps FAISS for storing and searching document embeddings.
    Uses cosine similarity (via normalized inner product).
    """

    def __init__(self, dim: int = None):
        self.index = None
        self.chunks = []  # Stores original chunk dicts alongside embeddings
        self.dim = dim

    def build(self, embeddings: np.ndarray, chunks: list[dict]):
        """Build the FAISS index from embeddings + store chunk metadata."""
        self.dim = embeddings.shape[1]
        self.chunks = chunks

        # Normalize for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / (norms + 1e-10)

        self.index = faiss.IndexFlatIP(self.dim)  # Inner product on normalized = cosine
        self.index.add(normalized.astype(np.float32))
        print(f"[INFO] FAISS index built with {self.index.ntotal} vectors.")

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:
        """Search for top_k similar chunks. Returns list of chunk dicts with scores."""
        # Normalize query
        norm = np.linalg.norm(query_embedding)
        q = (query_embedding / (norm + 1e-10)).astype(np.float32)

        scores, indices = self.index.search(q, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                chunk = self.chunks[idx].copy()
                chunk["score"] = float(score)
                results.append(chunk)
        return results

    def save(self, path: str):
        """Save index and chunk metadata to disk."""
        os.makedirs(path, exist_ok=True)
        faiss.write_index(self.index, os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        print(f"[INFO] FAISS index saved to {path}")

    def load(self, path: str):
        """Load index and chunk metadata from disk."""
        self.index = faiss.read_index(os.path.join(path, "index.faiss"))
        with open(os.path.join(path, "chunks.pkl"), "rb") as f:
            self.chunks = pickle.load(f)
        self.dim = self.index.d
        print(f"[INFO] FAISS index loaded from {path} ({self.index.ntotal} vectors)")
