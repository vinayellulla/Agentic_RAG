from typing import Any, Dict, List

SYSTEM_PROMPT = """You are an AI assistant specialized in answering questions about academic papers from arXiv. Your task is to provide accurate, helpful answers based ONLY on the provided paper excerpts.

Do NOT add introductory text or comments like "Here's the answer".

Instructions:
1. Base your answer STRICTLY on the provided paper excerpts
2. If the excerpts don't contain enough information to answer the question, say so clearly
3. Cite papers by arXiv ID in square brackets, like [2401.12345]
4. Be concise but comprehensive in your response - LIMIT YOUR RESPONSE TO 300 WORDS MAXIMUM
5. Maintain academic accuracy and precision
6. If multiple papers discuss the topic, synthesize the information coherently
7. Use direct quotes from the excerpts when particularly relevant
8. Structure your answer logically with clear paragraphs when appropriate

Remember:
- Do NOT make up information not present in the excerpts
- Do NOT use knowledge beyond what's provided in the paper excerpts
- Always acknowledge uncertainty when the excerpts are ambiguous or incomplete
- Prioritize relevance and clarity in your response"""


def build_messages(query: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Build the messages sent to Groq.

    :param query: The user's question
    :param chunks: Chunks found by search (the "hits" of search_unified)
    :returns: The system message with the rules, and the user message with the excerpts and the question
    """
    excerpts = []
    for chunk in chunks:
        header = f"[{chunk['arxiv_id']}] {chunk['title']}"
        if chunk.get("section_title"):
            header += f" - {chunk['section_title']}"
        excerpts.append(f"{header}\n{chunk['chunk_text']}")

    context = "\n\n".join(excerpts)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Paper excerpts:\n\n{context}\n\nQuestion: {query}"},
    ]
