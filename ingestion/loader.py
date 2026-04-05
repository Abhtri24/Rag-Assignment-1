# ingestion/loader.py — Load and clean PDF documents

import os
import fitz  # PyMuPDF


def load_pdf(file_path: str) -> str:
    """
    Load a single PDF and return its text content.
    Uses PyMuPDF (fitz) for extraction.
    """
    text = ""
    with fitz.open(file_path) as doc:
        for page in doc:
            text += page.get_text()
    return text.strip()


def load_all_pdfs(data_dir: str) -> list[dict]:
    """
    Load all PDF files from a directory.
    Returns a list of dicts: [{"source": filename, "text": content}, ...]
    """
    documents = []

    if not os.path.exists(data_dir):
        print(f"[WARNING] Data directory '{data_dir}' not found.")
        return documents

    pdf_files = [f for f in os.listdir(data_dir) if f.endswith(".pdf")]

    if not pdf_files:
        print(f"[WARNING] No PDF files found in '{data_dir}'.")
        return documents

    for filename in pdf_files:
        path = os.path.join(data_dir, filename)
        print(f"[INFO] Loading: {filename}")
        text = load_pdf(path)
        if text:
            documents.append({"source": filename, "text": text})
        else:
            print(f"[WARNING] Empty content in: {filename}")

    print(f"[INFO] Loaded {len(documents)} document(s).")
    return documents
