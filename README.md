# LangChain RAG Chatbot

## Setup
1. Install Ollama and pull model:
   ```bash
   ollama pull llama3.2
    ```
2. Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```
3. Build vector store:
    ```bash
    python build_vector_store.py
    ```
4. Run API:
    ```bash
    uvicorn app.main:app --reload --log-level info
    ```
5. API Usage
### POST /api/chat

Request:
```json
{
  "question": "Your question here"
}
```

Response:
```json
{
  "answer": "The answer to your question here",
   "session_id":"STRING"
  "latency_seconds": "seconds"
}
```

