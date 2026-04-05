# ingestion/chunker.py — Split documents into smaller chunks

from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_documents(documents: list[dict], chunk_size: int, chunk_overlap: int) -> list[dict]:
    """
    Split a list of document dicts into smaller text chunks.

    Args:
        documents: Output from loader.load_all_pdfs()
        chunk_size: Max characters per chunk (e.g. 500 or 1000)
        chunk_overlap: Overlap between consecutive chunks (e.g. 50 or 100)

    Returns:
        List of chunk dicts: [{"source": ..., "text": ..., "chunk_id": ...}]
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""]  # tries these in order
    )

    chunks = []
    for doc in documents:
        raw_chunks = splitter.split_text(doc["text"])
        for i, chunk_text in enumerate(raw_chunks):
            chunks.append({
                "source": doc["source"],
                "chunk_id": i,
                "text": chunk_text.strip()
            })

    print(f"[INFO] Created {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap}).")
    return chunks
