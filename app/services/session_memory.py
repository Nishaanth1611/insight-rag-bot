# app/services/session_memory.py
import time
import uuid
from langchain.memory import ConversationBufferMemory

SESSION_TTL_SECONDS = 10 * 60  # 10 minutes


class SessionMemoryManager:
    """
    Manages conversation memory per session with TTL.
    """

    def __init__(self):
        self._sessions = {}  
        # session_id -> { "memory": ConversationBufferMemory, "last_access": float }

    def _cleanup_expired_sessions(self):
        """Remove expired sessions"""
        now = time.time()
        expired = [
            sid for sid, data in self._sessions.items()
            if now - data["last_access"] > SESSION_TTL_SECONDS
        ]

        for sid in expired:
            del self._sessions[sid]

    def get_or_create_session(self, session_id: str | None = None):
        self._cleanup_expired_sessions()

        # Create new session if not provided or expired
        if not session_id or session_id not in self._sessions:
            session_id = str(uuid.uuid4())
            self._sessions[session_id] = {
                "memory": ConversationBufferMemory(
                    memory_key="chat_history",
                    return_messages=True,
                    output_key="answer", 
                ),
                "last_access": time.time()
            }
        else:
            self._sessions[session_id]["last_access"] = time.time()

        return session_id, self._sessions[session_id]["memory"]
