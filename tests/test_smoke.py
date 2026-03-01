# rag_fastapi/tests/test_smoke.py
import os
import tempfile
from fastapi.testclient import TestClient
from app.main import app # type: ignore

client = TestClient(app)

def test_upload_txt():
    content = b"Hello world. This is a test document."
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as f:
        f.write(content)
        f.flush()
        f.seek(0)
        files = {"files": (os.path.basename(f.name), open(f.name, "rb"), "text/plain")}
        response = client.post("/upload", files=files)
        assert response.status_code == 200
        assert response.json()["status"] == "success"
    os.unlink(f.name)

def test_chat_no_context(monkeypatch):
    # Mock retriever to return empty
    from app import rag_engine
    monkeypatch.setattr(rag_engine.RAGEngine, "retrieve", lambda self, q: [])
    response = client.post("/chat", json={"question": "What is RAG?"})
    assert response.status_code == 200
    assert b"No relevant context found" in response.content