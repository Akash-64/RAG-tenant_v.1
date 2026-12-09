from types import SimpleNamespace

from app.services import eval_service
from tests.conftest import install_topic_embeddings


async def test_eval_dashboard_page_serves_html(client):
    resp = await client.get("/eval-dashboard")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "RAG Evaluation Dashboard" in resp.text
    assert "/eval/run" in resp.text


async def test_eval_defaults_requires_auth_and_returns_curated_questions(client, make_client):
    anon = await make_client()
    assert (await anon.get("/eval/defaults")).status_code == 401

    resp = await client.get("/eval/defaults")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["corpus"]) == 3
    assert len(body["questions"]) == 12
    assert "system_prompt" in body and body["system_prompt"]
    for q in body["questions"]:
        if q["type"] == "no_answer":
            assert q["gold_passage"] is None
            assert q["expected_answer"] is None
        else:
            assert q["gold_passage"]
            assert q["expected_answer"]


def test_eval_scoring_helpers():
    chunks = [
        (SimpleNamespace(content="irrelevant paragraph"), "eval_product_faq.txt", 0.5),
        (SimpleNamespace(content="Employees get 20 days of annual leave per calendar year."), "eval_leave_policy.txt", 0.1),
    ]
    ret = eval_service.score_retrieval("20 days of annual leave", "eval_leave_policy.txt", chunks, top_k=2)
    assert ret["recall"] == 1.0
    assert ret["precision"] == 0.5
    assert ret["mrr"] == 0.5
    assert ret["source_hit"] == 1.0
    assert ret["first_hit_rank"] == 2

    f1 = eval_service.answer_token_f1("Employees receive 20 days of annual leave [1].", "20 days of annual leave")
    assert f1 is not None and f1 > 0.7


async def test_eval_run_retrieval_only_and_chunk_size_comparison(client, monkeypatch):
    install_topic_embeddings(monkeypatch)

    small = await client.post(
        "/eval/run",
        json={
            "run_name": "Small chunks",
            "chunk_size": 40,
            "chunk_overlap": 10,
            "top_k": 5,
            "run_generation": False,
            "use_builtin_corpus": True,
        },
    )
    assert small.status_code == 200, small.text
    small_body = small.json()
    assert small_body["summary"]["total_questions"] == 12
    assert small_body["summary"]["labeled_questions"] == 10
    assert small_body["summary"]["no_answer_questions"] == 2
    assert small_body["summary"]["avg_retrieval_ms"] >= 0
    assert small_body["summary"]["recall_at_k"] is not None

    # Different chunk_size triggers fresh chunking without duplicate error
    large = await client.post(
        "/eval/run",
        json={
            "run_name": "Large chunks",
            "chunk_size": 300,
            "chunk_overlap": 20,
            "top_k": 3,
            "run_generation": False,
            "use_builtin_corpus": True,
        },
    )
    assert large.status_code == 200, large.text
    large_body = large.json()
    assert large_body["summary"]["total_chunks_in_scope"] < small_body["summary"]["total_chunks_in_scope"]


async def test_eval_run_with_generation_custom_prompt_and_refusal(client, monkeypatch):
    seen_prompts: list[str] = []

    async def fake_chat(messages):
        seen_prompts.append(messages[0]["content"])
        q_text = messages[-1]["content"].split("QUESTION: ")[-1]
        if "Enterprise" in q_text or "mercury" in q_text:
            return "I don't know based on the provided documents."
        return "Full-time employees accrue 20 days of annual leave per calendar year [1]."

    monkeypatch.setattr("app.services.generation_service.get_chat_completion", fake_chat)

    resp = await client.post(
        "/eval/run",
        json={
            "run_name": "Custom prompt",
            "chunk_size": 250,
            "chunk_overlap": 25,
            "top_k": 5,
            "run_generation": True,
            "system_prompt": "Always cite [1] concisely.",
            "use_builtin_corpus": True,
            "questions": [
                {
                    "id": "q1",
                    "type": "factoid",
                    "question": "How many days of annual leave?",
                    "expected_answer": "20 days of annual leave per calendar year",
                    "gold_document": "eval_leave_policy.txt",
                    "gold_passage": "20 days of annual leave per calendar year",
                },
                {
                    "id": "q2",
                    "type": "no_answer",
                    "question": "What is the boiling point of mercury in Celsius?",
                    "expected_answer": None,
                    "gold_document": None,
                    "gold_passage": None,
                },
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["system_prompt"] == "Always cite [1] concisely."
    assert all(p == "Always cite [1] concisely." for p in seen_prompts)
    assert body["summary"]["correct_refusal_rate"] == 1.0
    assert body["summary"]["citation_valid_rate"] == 1.0
    assert body["summary"]["avg_answer_f1"] > 0.5
    assert body["summary"]["avg_total_ms"] >= 0


async def test_eval_run_max_distance_filters_weak_matches(client, monkeypatch):
    install_topic_embeddings(monkeypatch)
    await client.post(
        "/documents",
        files={"file": ("finance.txt", b"Quarterly revenue grew 20 percent.")},
        params={"chunk_size": 500, "chunk_overlap": 0},
    )
    # "cat" topic vector is orthogonal to "revenue" topic vector (cosine distance = 1.0)
    resp = await client.post(
        "/eval/run",
        json={
            "run_name": "Strict distance",
            "top_k": 5,
            "max_distance": 0.5,
            "run_generation": False,
            "use_builtin_corpus": False,
            "questions": [
                {
                    "id": "n1",
                    "type": "no_answer",
                    "question": "How many kittens are there?",
                }
            ],
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["results"][0]["retrieved_count"] == 0


async def test_eval_run_viewer_cannot_ingest_builtin_corpus(client, make_client):
    u = await client.post(
        "/users",
        json={"email": "viewer@default.test", "password": "password-123", "role": "viewer"},
    )
    assert u.status_code == 201
    viewer = await make_client(login=("viewer@default.test", "password-123"))

    denied = await viewer.post("/eval/run", json={"use_builtin_corpus": True})
    assert denied.status_code == 403

    allowed = await viewer.post(
        "/eval/run",
        json={
            "use_builtin_corpus": False,
            "questions": [{"id": "q1", "type": "factoid", "question": "hello"}],
        },
    )
    assert allowed.status_code == 200
