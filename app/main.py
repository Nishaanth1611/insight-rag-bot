from app.utils.logger import setup_logger

setup_logger()

import logging
from fastapi import FastAPI
from app.api.chat import router as chat_router

logging.info("LOGGER INITIALIZED")

app = FastAPI(
    title="LangChain RAG Chatbot",
    description="Chatbot using LangChain, Ollama, and FAISS",
    version="1.0.0",
)

app.include_router(chat_router, prefix="/api")
