# vectorstores/chroma_store.py — ChromaDB-based vector store

import chromadb
from chromadb.config import Settings
import numpy as np


class ChromaStore:
    """
    Wraps ChromaDB for storing and searching document embeddings.
    Uses cosine similarity by default.
    """

    COLLECTION_NAME = "rag_documents"

    def __init__(self, persist_dir: str = "vectorstores/chroma_db"):
        self.persist_dir = persist_dir
        self.client = chromadb.PersistentClient(path=persist_dir)
        self.collection = None

    def build(self, embeddings: np.ndarray, chunks: list[dict]):
        """Build/reset the collection and add all embeddings + metadata."""
        # Delete existing collection if it exists
        try:
            self.client.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"}
        )

        ids = [f"chunk_{i}" for i in range(len(chunks))]
        texts = [c["text"] for c in chunks]
        metadatas = [{"source": c["source"], "chunk_id": str(c["chunk_id"])} for c in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas
        )
        print(f"[INFO] Chroma collection built with {len(chunks)} chunks.")

    def search(self, query_embedding: np.ndarray, top_k: int) -> list[dict]:
        """Search for top_k similar chunks. Returns list of chunk dicts with scores."""
        if self.collection is None:
            self.collection = self.client.get_collection(self.COLLECTION_NAME)

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k,
            include=["documents", "metadatas", "distances"]
        )

        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        ):
            chunks.append({
                "text": doc,
                "source": meta["source"],
                "chunk_id": int(meta["chunk_id"]),
                "score": 1 - dist  # Chroma returns distance; convert to similarity
            })
        return chunks

    def load(self):
        """Load existing collection from disk (auto-loaded via PersistentClient)."""
        self.collection = self.client.get_collection(self.COLLECTION_NAME)
        print(f"[INFO] Chroma collection loaded: {self.collection.count()} vectors")
