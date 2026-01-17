import time, logging
from fastapi import APIRouter

from app.models.schemas import ChatRequest, ChatResponse
from app.services.chain import get_chat_chain
from app.services.query_classifier import QueryClassifier, QueryType
from app.services.general_chat import handle_general_chat

router = APIRouter()
classifier = QueryClassifier()


@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    start_time = time.time()
    session_id = request.session_id  # may be None

    logging.info(
        f"📥 Received question | "
        f"Session={session_id or 'NEW'} | "
        f"Question='{request.question}'"
    )

    query_type = classifier.classify(request.question)

    if query_type in {QueryType.GREETING, QueryType.GENERAL_CHAT}:
        answer = handle_general_chat(request.question)

        # ✅ Ensure session exists even for greetings
        session_id, _ = get_chat_chain(session_id)

    else:
        session_id, chain = get_chat_chain(session_id)
        result = chain.invoke({"question": request.question})
        answer = result["answer"]

    total_time = time.time() - start_time

    return ChatResponse(
        answer=answer,
        session_id=session_id,          # ✅ REQUIRED
        latency_seconds=round(total_time, 2)
    )
