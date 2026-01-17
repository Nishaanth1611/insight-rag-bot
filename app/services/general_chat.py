from langchain_community.llms import Ollama
from app.core.config import OLLAMA_MODEL


def handle_general_chat(question: str) -> str:
    llm = Ollama(
        model=OLLAMA_MODEL,
        temperature=0.7,
        num_predict=120
    )

    prompt = f"""
You are a friendly, conversational AI assistant.
Respond naturally and briefly.

User: {question}
Assistant:
"""

    return llm.invoke(prompt)
