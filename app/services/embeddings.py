from langchain_community.embeddings import HuggingFaceEmbeddings
from app.core.config import EMBEDDING_MODEL


from langchain_community.embeddings import HuggingFaceEmbeddings

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

