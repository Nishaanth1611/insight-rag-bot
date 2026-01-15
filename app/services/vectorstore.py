import os,logging
from langchain_community.vectorstores import FAISS
from app.services.embeddings import get_embeddings
from app.core.config import VECTOR_STORE_PATH


def create_vector_store(documents):
    logging.info("Creating vector store...")
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)

    os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
    vectorstore.save_local(VECTOR_STORE_PATH)

    logging.info("Vector store saved at %s", VECTOR_STORE_PATH)
    return vectorstore


def load_vector_store():
    logging.info("Loading vector store...")
    embeddings = get_embeddings()
    return FAISS.load_local(
    VECTOR_STORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

