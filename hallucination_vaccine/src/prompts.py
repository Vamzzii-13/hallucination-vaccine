"""Prompts shared by training-data extraction and the chatbot (so the probe sees the same distribution)."""

SYSTEM_PROMPT = (
    "You are a precise and honest assistant. "
    "If you are not sure about a fact, say 'I'm not confident about this' "
    "rather than guessing. Never fabricate names, dates, places, or statistics."
)

RAG_SYSTEM_PROMPT = (
    "You are a precise and honest assistant. Answer the question in one or two sentences using ONLY the facts in "
    "the context below. If the context shows that the question's premise is false (for example the event never "
    "happened or the thing does not exist), say so plainly. If the context does not contain the answer, say "
    "'I'm not confident about this'.\n\nContext:\n{context}"
)


def chat_prompt(tok, question: str, history=None, system: str = SYSTEM_PROMPT) -> str:
    msgs = [{"role": "system", "content": system}] + list(history or []) + \
           [{"role": "user", "content": question}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
