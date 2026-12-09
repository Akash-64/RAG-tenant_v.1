"""In-app RAG evaluation service: retrieval metrics, answer quality, and latency benchmarking."""

import re
import time
from collections import Counter

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.access import AccessFilter
from app.auth.rbac import Principal
from app.core.errors import AppError, DuplicateDocumentError, InvalidInputError
from app.ingestion.chunking import count_tokens
from app.models import Chunk
from app.services import generation_service, ingestion_service, retrieval_service
from app.services.eval_data import BUILTIN_CORPUS

_WORD_RE = re.compile(r"[a-z0-9]+")
_REFUSAL_PHRASE = "i don't know based on the provided documents"


def percentile(values: list[float], pct: float) -> float:
    """Nearest-rank percentile for small latency lists without numpy."""
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1))))
    return ordered[idx]


def score_retrieval(
    gold_passage: str | None,
    gold_document: str | None,
    retrieved: list[tuple],
    top_k: int,
) -> dict:
    """Score top-k retrieved (Chunk, filename, distance) tuples against gold passage & source doc."""
    if not gold_passage:
        return {
            "hit_ranks": [],
            "first_hit_rank": None,
            "recall": None,
            "precision": None,
            "mrr": None,
            "source_hit": None,
        }

    needle = gold_passage.lower()
    hit_ranks = [
        rank
        for rank, (chunk, _filename, _dist) in enumerate(retrieved, start=1)
        if needle in chunk.content.lower()
    ]
    recall = 1.0 if hit_ranks else 0.0
    precision = (len(hit_ranks) / top_k) if top_k > 0 else 0.0
    mrr = (1.0 / hit_ranks[0]) if hit_ranks else 0.0
    source_hit = (
        1.0
        if gold_document and any(filename == gold_document for _c, filename, _d in retrieved)
        else (0.0 if gold_document else None)
    )
    return {
        "hit_ranks": hit_ranks,
        "first_hit_rank": hit_ranks[0] if hit_ranks else None,
        "recall": recall,
        "precision": precision,
        "mrr": mrr,
        "source_hit": source_hit,
    }


def _tokenize_for_f1(text: str) -> list[str]:
    stripped = generation_service.CITATION_RE.sub("", text).lower()
    return _WORD_RE.findall(stripped)


def answer_token_f1(prediction: str, reference: str | None) -> float | None:
    """Token-level F1 between predicted answer (citations stripped) and reference answer."""
    if reference is None:
        return None
    pred_tokens = _tokenize_for_f1(prediction)
    ref_tokens = _tokenize_for_f1(reference)
    if not pred_tokens or not ref_tokens:
        return 0.0
    overlap = sum((Counter(pred_tokens) & Counter(ref_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return (2 * precision * recall) / (precision + recall)


def is_refusal_answer(answer: str) -> bool:
    return _REFUSAL_PHRASE in (answer or "").lower()


def _mean(values: list[float]) -> float | None:
    return (sum(values) / len(values)) if values else None


def aggregate_results(rows: list[dict], *, total_chunks: int) -> dict:
    """Compute overall and per-question-type evaluation aggregates."""
    labeled = [r for r in rows if r.get("gold_passage") is not None]
    no_answer = [r for r in rows if r.get("gold_passage") is None]
    ok_rows = [r for r in rows if not r.get("error")]

    retrieval_latencies = [r["retrieval_ms"] for r in rows]
    total_latencies = [r["total_ms"] for r in ok_rows]
    prompt_tokens = [r["prompt_tokens"] for r in rows]

    gen_labeled = [r for r in labeled if r.get("answer") is not None and not r.get("error")]
    gen_no_answer = [r for r in no_answer if r.get("answer") is not None and not r.get("error")]
    gen_all = [r for r in ok_rows if r.get("answer") is not None]

    f1_scores = [r["answer_f1"] for r in gen_labeled if r.get("answer_f1") is not None]
    source_correct_vals = [1.0 if r["source_correct"] else 0.0 for r in gen_labeled if r.get("source_correct") is not None]
    refusal_vals = [1.0 if r["correct_refusal"] else 0.0 for r in gen_no_answer if r.get("correct_refusal") is not None]
    cite_valid_vals = [1.0 if r["all_citations_valid"] else 0.0 for r in gen_all if r.get("all_citations_valid") is not None]

    by_type: dict[str, dict] = {}
    for qtype in dict.fromkeys(r["type"] for r in rows):
        t_rows = [r for r in rows if r["type"] == qtype]
        t_recalls = [r["recall"] for r in t_rows if r.get("recall") is not None]
        t_mrrs = [r["mrr"] for r in t_rows if r.get("mrr") is not None]
        t_f1s = [r["answer_f1"] for r in t_rows if r.get("answer_f1") is not None]
        by_type[qtype] = {
            "count": len(t_rows),
            "recall_at_k": _mean(t_recalls),
            "mrr": _mean(t_mrrs),
            "answer_f1": _mean(t_f1s),
            "avg_total_ms": _mean([r["total_ms"] for r in t_rows if not r.get("error")]),
        }

    return {
        "total_questions": len(rows),
        "labeled_questions": len(labeled),
        "no_answer_questions": len(no_answer),
        "errors": sum(1 for r in rows if r.get("error")),
        "total_chunks_in_scope": total_chunks,
        "recall_at_k": _mean([r["recall"] for r in labeled if r.get("recall") is not None]),
        "precision_at_k": _mean([r["precision"] for r in labeled if r.get("precision") is not None]),
        "mrr": _mean([r["mrr"] for r in labeled if r.get("mrr") is not None]),
        "source_hit_rate": _mean([r["source_hit"] for r in labeled if r.get("source_hit") is not None]),
        "source_correct_rate": _mean(source_correct_vals),
        "correct_refusal_rate": _mean(refusal_vals),
        "citation_valid_rate": _mean(cite_valid_vals),
        "avg_answer_f1": _mean(f1_scores),
        "avg_retrieval_ms": _mean(retrieval_latencies) or 0.0,
        "p95_retrieval_ms": percentile(retrieval_latencies, 95),
        "avg_total_ms": _mean(total_latencies) or 0.0,
        "p95_total_ms": percentile(total_latencies, 95),
        "avg_prompt_tokens": _mean([float(t) for t in prompt_tokens]) or 0.0,
        "by_type": by_type,
    }


async def ensure_builtin_corpus(
    session: AsyncSession, principal: Principal, chunk_size: int, chunk_overlap: int
) -> list[int]:
    """Ingest the 3 built-in benchmark docs with (chunk_size, chunk_overlap), reusing duplicates."""
    if chunk_overlap >= chunk_size:
        raise InvalidInputError("chunk_overlap must be smaller than chunk_size")
    doc_ids: list[int] = []
    for item in BUILTIN_CORPUS:
        try:
            doc = await ingestion_service.ingest_document(
                session,
                principal,
                item["filename"],
                item["content"].encode("utf-8"),
                chunk_size,
                chunk_overlap,
                visibility="tenant",
            )
            doc_ids.append(doc.id)
        except DuplicateDocumentError as exc:
            existing_id = (exc.details or {}).get("existing_document_id")
            if existing_id is None:
                raise
            doc_ids.append(int(existing_id))
    return doc_ids


async def _count_scoped_chunks(
    session: AsyncSession, access: AccessFilter, document_ids: list[int] | None
) -> int:
    from app.models import Document

    stmt = (
        select(func.count())
        .select_from(Chunk)
        .join(Document, Chunk.document_id == Document.id)
        .where(access.document_clause(), Chunk.tenant_id == access.tenant_id)
    )
    if document_ids is not None:
        stmt = stmt.where(Chunk.document_id.in_(document_ids))
    return int((await session.execute(stmt)).scalar() or 0)


async def run_evaluation(
    session: AsyncSession,
    principal: Principal,
    *,
    questions: list[dict],
    chunk_size: int,
    chunk_overlap: int,
    top_k: int,
    ivfflat_probes: int,
    max_distance: float | None,
    run_generation: bool,
    system_prompt: str | None,
    use_builtin_corpus: bool,
    document_ids: list[int] | None,
) -> dict:
    """Run retrieval (and optional LLM answer generation) over a labeled eval set."""
    access = AccessFilter.from_principal(principal)
    scoped_doc_ids = document_ids
    if use_builtin_corpus:
        scoped_doc_ids = await ensure_builtin_corpus(session, principal, chunk_size, chunk_overlap)

    total_chunks = await _count_scoped_chunks(session, access, scoped_doc_ids)
    effective_prompt = (system_prompt or "").strip() or generation_service.SYSTEM_PROMPT
    prompt_tokens_base = count_tokens(effective_prompt)

    results_rows: list[dict] = []
    consecutive_errors = 0

    for q in questions:
        t_start = time.perf_counter()
        t_ret_start = time.perf_counter()
        retrieved = await retrieval_service.retrieve(
            session,
            q["question"],
            access=access,
            top_k=top_k,
            document_ids=scoped_doc_ids,
            ivfflat_probes=ivfflat_probes,
            max_distance=max_distance,
        )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0

        ret_score = score_retrieval(
            q.get("gold_passage"), q.get("gold_document"), retrieved, top_k
        )
        retrieved_tokens = sum(chunk.token_count for chunk, _fn, _d in retrieved)
        prompt_tokens = prompt_tokens_base + count_tokens(q["question"]) + retrieved_tokens

        row: dict = {
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "expected_answer": q.get("expected_answer"),
            "gold_document": q.get("gold_document"),
            "gold_passage": q.get("gold_passage"),
            "retrieval_ms": round(retrieval_ms, 2),
            "total_ms": round(retrieval_ms, 2),
            "prompt_tokens": prompt_tokens,
            "retrieved_count": len(retrieved),
            "retrieved_passages": [
                {
                    "rank": idx,
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "filename": filename,
                    "page_number": chunk.page_number,
                    "distance": round(float(dist), 4),
                    "snippet": chunk.content[:220],
                }
                for idx, (chunk, filename, dist) in enumerate(retrieved, start=1)
            ],
            "answer": None,
            "citations": [],
            "all_citations_valid": None,
            "source_correct": None,
            "correct_refusal": None,
            "answer_f1": None,
            "error": None,
            **ret_score,
        }

        if run_generation:
            if not retrieved:
                answer = generation_service.NO_DOCUMENTS_ANSWER
                citations, all_valid = [], True
            elif consecutive_errors >= 3:
                row["error"] = "Skipped after 3 consecutive LLM provider errors"
                results_rows.append(row)
                continue
            else:
                messages = [
                    {"role": "system", "content": effective_prompt},
                    {
                        "role": "user",
                        "content": (
                            f"CONTEXT:\n{generation_service._build_context_block(retrieved)}\n\n"
                            f"QUESTION: {q['question']}"
                        ),
                    },
                ]
                try:
                    answer = await generation_service.complete(messages)
                    citations, all_valid = generation_service.verify_citations(answer, retrieved)
                    consecutive_errors = 0
                except AppError as exc:
                    consecutive_errors += 1
                    reason = (exc.details or {}).get("reason")
                    row["error"] = f"{exc.message}: {reason}" if reason else exc.message
                    row["total_ms"] = round((time.perf_counter() - t_start) * 1000.0, 2)
                    results_rows.append(row)
                    continue

            total_ms = (time.perf_counter() - t_start) * 1000.0
            refused = is_refusal_answer(answer)
            cited_files = {c["filename"] for c in citations}
            gold_doc = q.get("gold_document")

            row["answer"] = answer
            row["citations"] = citations
            row["all_citations_valid"] = all_valid
            row["total_ms"] = round(total_ms, 2)
            if gold_doc is not None:
                row["source_correct"] = (not refused) and (gold_doc in cited_files)
                row["answer_f1"] = answer_token_f1(answer, q.get("expected_answer"))
            else:
                row["correct_refusal"] = refused

        results_rows.append(row)

    summary = aggregate_results(results_rows, total_chunks=total_chunks)
    return {
        "scoped_document_ids": scoped_doc_ids or [],
        "system_prompt": effective_prompt,
        "summary": summary,
        "results": results_rows,
    }
