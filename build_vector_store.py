from app.services.loader import load_pdf
from app.services.vectorstore import create_vector_store
from app.core.config import DATA_PATH

documents = load_pdf(str(DATA_PATH))
create_vector_store(documents)

print("Vector store created successfully.")