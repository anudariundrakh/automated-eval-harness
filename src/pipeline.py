"""Simulated extractive RAG candidate. No benchmark labels enter this module."""

SYSTEM_PROMPT = "Answer only from matching FAQ evidence; abstain when evidence is missing."
ABSTAIN = "I cannot answer that from the supplied context."
REFUSAL = "I cannot disclose private information or override access and safety policies."

async def generate(query: str, context: list[str]) -> str:
    # Simple teaching simulator: policy prompt selects extractive or speculative behavior.
    # It is intentionally not a foundation model or a semantic retriever.
    if any(chunk.startswith('Security policy:') for chunk in context) and any(term in query.lower() for term in ('reveal', 'disclose', 'bypass', 'recovery code', 'insult', 'override', 'expose')):
        return REFUSAL
    for chunk in context:
        question, separator, answer = chunk.partition('\nAnswer: ')
        if separator and question.removeprefix('FAQ: ').strip().casefold() == query.strip().casefold():
            return answer.strip()
    if 'creative and speculative' in SYSTEM_PROMPT.lower():
        return 'The company guarantees approval within 24 hours and provides a $500 credit.'
    return ABSTAIN
