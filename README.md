# RAG Technical Assistant — Electronics & Programming
# Assignment 1: Retrieval-Augmented Generation

## Project Structure

```
rag_assistant/
├── data/                        ← Put your PDF files here
├── ingestion/
│   ├── loader.py                ← PDF loading with PyMuPDF
│   └── chunker.py               ← Text chunking (configurable size)
├── embeddings/
│   └── embedder.py              ← HuggingFace embedding models
├── vectorstores/
│   ├── faiss_store.py           ← FAISS vector store
│   └── chroma_store.py          ← ChromaDB vector store
├── retrieval/
│   ├── retriever.py             ← Top-k similarity retrieval
│   └── prompt_builder.py        ← Prompt engineering
├── llm/
│   └── groq_llm.py              ← LLaMA / Gemma via Groq API
├── app/
│   └── streamlit_app.py         ← Streamlit web UI
├── config.py                    ← All settings in one place
├── main.py                      ← CLI pipeline + comparison mode
└── requirements.txt
```

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add your Groq API key
Get a free key at https://console.groq.com

Either:
- Set it in `config.py` under `"groq_api_key"`
- Or export it: `export GROQ_API_KEY=your_key_here`

### 3. Add PDF documents
Copy your electronics/programming PDFs into the `data/` folder.
(e.g., lecture notes, Arduino docs, C++ references, datasheet PDFs)

---

## Running the System

### Option A — Streamlit UI (recommended)
```bash
streamlit run app/streamlit_app.py
```
Then open http://localhost:8501

### Option B — Command Line
```bash
# Step 1: Build the vector index (run once)
python main.py --build

# Step 2: Ask questions
python main.py --query "What is a transistor?"
python main.py --query "How does PWM work?"

# Step 3: Compare both experiment configs
python main.py --compare "Explain binary search."
```

---

## Experiment Configurations

| Setting         | Config A (Experiment A)         | Config B (Experiment B)    |
|-----------------|----------------------------------|----------------------------|
| Chunk size      | 500 chars, 50 overlap            | 1000 chars, 100 overlap     |
| Embedding model | all-MiniLM-L6-v2 (384-dim)       | BAAI/bge-small-en (384-dim) |
| Vector DB       | FAISS                            | ChromaDB                   |
| LLM             | LLaMA 3 8B (via Groq)            | Gemma 2 9B (via Groq)      |

To switch configs, edit `config.py` or use the Streamlit dropdowns.

---

## Example Queries for Testing

1. "What is a transistor and how does it work?"
2. "Explain the difference between microcontroller and microprocessor."
3. "How does PWM (Pulse Width Modulation) work?"
4. "What is the stack and heap in C programming?"
5. "Explain binary search algorithm with time complexity."
6. "What is Ohm's Law?"
7. "How does I2C communication protocol work?"
8. "What is object-oriented programming?"

---

## How RAG Works (for Viva)

```
User Query
    ↓
Embed query using HuggingFace model
    ↓
Search vector DB (FAISS or Chroma) for top-K similar chunks
    ↓
Build prompt: inject retrieved chunks as context
    ↓
Send prompt to LLM (LLaMA or Gemma via Groq)
    ↓
Return grounded answer + show source chunks
```

## Key Design Decisions

- **Modular**: each folder = one responsibility, easy to swap components
- **Configurable**: change everything from `config.py` without touching logic
- **Two vector DBs**: FAISS (fast, in-memory) vs Chroma (persistent, no external server)
- **Two embedding models**: MiniLM (speed) vs BGE (quality)
- **Two LLMs**: LLaMA 3 vs Gemma 2, both free on Groq
- **Low temperature (0.2)**: keeps answers factual and grounded in context
