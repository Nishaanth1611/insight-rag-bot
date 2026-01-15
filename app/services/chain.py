import time, logging
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA

from app.core.prompt import CHAT_PROMPT
from app.services.vectorstore import load_vector_store
from app.core.config import OLLAMA_MODEL, TOP_K, TEMPERATURE


def get_qa_chain():
    overall_start = time.time()
    logging.info("🔁 Starting QA chain initialization")

    logging.info("📦 Loading vector store...")
    vs_start = time.time()

    vectorstore = load_vector_store()

    vs_time = time.time() - vs_start
    logging.info(
        f"✅ Vector store loaded successfully | Time taken: {vs_time:.2f}s"
    )

    logging.info(
        f"🔎 Creating retriever | TOP_K={TOP_K}"
    )

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": TOP_K}
    )

    logging.info("✅ Retriever created")

    logging.info(
        f"🤖 Initializing Ollama LLM | "
        f"Model={OLLAMA_MODEL} | Temperature={TEMPERATURE}"
    )

    llm_start = time.time()

    llm = Ollama(
        model=OLLAMA_MODEL,
        temperature=TEMPERATURE,
        num_predict=120
    )

    llm_time = time.time() - llm_start
    logging.info(
        f"✅ Ollama LLM initialized | Time taken: {llm_time:.2f}s"
    )

    logging.info("🧠 Building RetrievalQA chain with custom prompt")

    chain_start = time.time()

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type_kwargs={"prompt": CHAT_PROMPT},
        return_source_documents=True,
    )

    chain_time = time.time() - chain_start
    logging.info(
        f"✅ RetrievalQA chain created | Time taken: {chain_time:.2f}s"
    )

    total_time = time.time() - overall_start
    logging.info(
        f"🚀 QA chain initialization complete | "
        f"Total time: {total_time:.2f}s"
    )

    return qa_chain
