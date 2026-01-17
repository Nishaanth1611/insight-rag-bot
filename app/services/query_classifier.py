from enum import Enum
from langchain_community.llms import Ollama
from app.core.config import OLLAMA_MODEL


class QueryType(str, Enum):
    GREETING = "greeting"
    GENERAL_CHAT = "general_chat"
    DOCUMENT_QUERY = "document_query"


class QueryClassifier:
    """
    Classifies user queries into categories
    to decide whether document retrieval is needed.
    """

    def __init__(self):
        self.llm = Ollama(
            model=OLLAMA_MODEL,
            temperature=0.0,
            num_predict=20
        )

    def classify(self, question: str) -> QueryType:
        prompt = f"""
Classify the following user message into ONE of these categories:
- greeting
- general_chat
- document_query

Rules:
- greeting: hello, hi, how are you, thanks
- general_chat: casual conversation, opinions, small talk
- document_query: requires information from a document

Respond ONLY with one word.

User message:
"{question}"
"""

        response = self.llm.invoke(prompt).strip().lower()

        if "greeting" in response:
            return QueryType.GREETING
        if "general" in response:
            return QueryType.GENERAL_CHAT

        return QueryType.DOCUMENT_QUERY
