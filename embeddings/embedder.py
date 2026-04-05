# embeddings/embedder.py — Generate embeddings using HuggingFace models

import numpy as np
from sentence_transformers import SentenceTransformer

# Cache loaded models so we don't reload on every call
_model_cache: dict = {}


def get_model(model_name: str) -> SentenceTransformer:
    """Load and cache a SentenceTransformer model."""
    if model_name not in _model_cache:
        print(f"[INFO] Loading embedding model: {model_name}")
        _model_cache[model_name] = SentenceTransformer(model_name)
    return _model_cache[model_name]


def embed_texts(texts: list[str], model_name: str) -> np.ndarray:
    """
    Generate embeddings for a list of text strings.

    Args:
        texts: List of strings to embed
        model_name: HuggingFace model name

    Returns:
        numpy array of shape (len(texts), embedding_dim)
    """
    model = get_model(model_name)
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    print(f"[INFO] Generated {len(embeddings)} embeddings, dim={embeddings.shape[1]}")
    return embeddings


def embed_query(query: str, model_name: str) -> np.ndarray:
    """Embed a single query string. Returns shape (1, dim)."""
    model = get_model(model_name)
    return model.encode([query], convert_to_numpy=True)
