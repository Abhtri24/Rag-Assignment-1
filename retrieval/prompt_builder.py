# retrieval/prompt_builder.py — Build the LLM prompt from retrieved chunks

PROMPT_TEMPLATE = """You are an expert in Electronics and Programming. Use ONLY the provided context to answer the question. If the answer is not found in the context, say 'I don't know.'

Context:
{context}

Question: {question}

Answer:"""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """
    Combine retrieved chunks into a single context and fill the prompt template.

    Args:
        question: User's original question
        chunks: Retrieved chunk dicts (each has "text" and "source")

    Returns:
        Formatted prompt string ready to send to the LLM
    """
    # Join chunks with separators and cite source
    context_parts = []
    for i, chunk in enumerate(chunks):
        context_parts.append(f"[Source {i+1}: {chunk['source']}]\n{chunk['text']}")
    context = "\n\n".join(context_parts)

    return PROMPT_TEMPLATE.format(context=context, question=question)
