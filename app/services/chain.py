import time, logging
from langchain_community.llms import Ollama
from langchain.chains import ConversationalRetrievalChain

from app.core.prompt import CHAT_PROMPT
from app.services.vectorstore import load_vector_store
from app.services.session_memory import SessionMemoryManager
from app.core.config import OLLAMA_MODEL, TOP_K, TEMPERATURE

memory_manager = SessionMemoryManager()


def get_chat_chain(session_id: str | None):
    overall_start = time.time()
    logging.info("🔁 Starting Conversational QA chain initialization")

    vectorstore = load_vector_store()

    retriever = vectorstore.as_retriever(
        search_kwargs={"k": TOP_K}
    )

    llm = Ollama(
        model=OLLAMA_MODEL,
        temperature=TEMPERATURE,
        #streaming=True,
        num_predict=120,
    )

    # ✅ FIX: session auto-generate + TTL handled here
    session_id, memory = memory_manager.get_or_create_session(session_id)

    chat_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        combine_docs_chain_kwargs={"prompt": CHAT_PROMPT},
        return_source_documents=True,
        output_key="answer",
    )


    total_time = time.time() - overall_start
    logging.info(
        f"🚀 Chat chain ready | Session={session_id} | Time={total_time:.2f}s"
    )

    return session_id, chat_chain
