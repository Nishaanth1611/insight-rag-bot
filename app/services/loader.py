from langchain_community.document_loaders import PyPDFLoader
import logging


def load_pdf(path: str):
    logging.info("Loading PDF from %s", path)
    loader = PyPDFLoader(path)
    documents = loader.load()
    logging.info("Loaded %d pages from PDF", len(documents))
    return documents
