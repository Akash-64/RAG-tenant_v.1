import httpx
from openai import AuthenticationError


async def test_dashboard_page_serves_html(client):
    resp = await client.get("/dashboard")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "Multi-Tenant RAG Dashboard" in resp.text
    assert "/documents" in resp.text
    assert "/ask" in resp.text


async def test_missing_llm_api_key_returns_clear_provider_error(client, monkeypatch):
    from app.core import llm_client
    from app.core.config import settings

    await client.post(
        "/documents",
        files={"file": ("guide.txt", b"Project Atlas was approved by Ada Lovelace.")},
        params={"chunk_size": 500, "chunk_overlap": 0},
    )
    monkeypatch.setattr("app.services.generation_service.get_chat_completion", llm_client.get_chat_completion)
    monkeypatch.setattr(settings, "llm_api_key", "sk-placeholder-set-in-env")

    resp = await client.post("/ask", json={"query": "Who approved Project Atlas?"})
    assert resp.status_code == 502
    body = resp.json()
    assert body["error"]["code"] == "provider_error"
    assert "LLM_API_KEY" in body["error"]["message"]


async def test_llm_auth_error_returns_helpful_provider_error(client, monkeypatch):
    await client.post(
        "/documents",
        files={"file": ("guide.txt", b"Project Atlas was approved by Ada Lovelace.")},
        params={"chunk_size": 500, "chunk_overlap": 0},
    )

    async def bad_auth(messages):
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(401, request=req)
        raise AuthenticationError("Invalid API Key", response=resp, body=None)

    monkeypatch.setattr("app.services.generation_service.get_chat_completion", bad_auth)

    resp = await client.post("/ask", json={"query": "Who approved Project Atlas?"})
    assert resp.status_code == 502
    body = resp.json()
    assert body["error"]["code"] == "provider_error"
    assert "LLM_API_KEY" in body["error"]["message"]
