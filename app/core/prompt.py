from langchain.prompts import PromptTemplate

CHAT_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""
Answer ONLY using the context.
If the answer is not explicitly present, say:
"Not found in the document."

Do NOT guess.
Do NOT explain.
Keep the answer to 2 to 3 sentences.

Context:
{context}

Question:
{question}

Answer:
"""
)
