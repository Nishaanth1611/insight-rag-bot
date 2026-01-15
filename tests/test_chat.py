from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)


def test_chat_endpoint():
    response = client.post(
        "/api/chat",
        json={"question": "What is this document about?"},
    )
    assert response.status_code == 200
    assert "answer" in response.json()
