from fastapi import APIRouter
from pydantic import BaseModel
from app.services.chain import get_qa_chain
import logging
import time

router = APIRouter()
qa_chain = get_qa_chain()  # loaded once at startup

class ChatRequest(BaseModel):
    question: str

@router.post("/chat")
def chat(request: ChatRequest):
    start_time = time.time()
    logging.info(f"📥 Received question: {request.question}")

    # ---- LLM + Retrieval timing ----
    llm_start = time.time()
    result = qa_chain.invoke({"query": request.question})
    llm_end = time.time()

    answer = result["result"]

    total_time = time.time() - start_time
    llm_time = llm_end - llm_start

    # ---- Logs ----
    logging.info(f"🧠 Answer generated in {llm_time:.2f} seconds")
    logging.info(f"📤 Final Answer: {answer}")
    logging.info(f"⏱ Total request time: {total_time:.2f} seconds")

    return {
        "answer": answer,
        "latency_seconds": round(total_time, 2)
    }
