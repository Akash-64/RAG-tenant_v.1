from pathlib import Path

from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.deps import require
from app.auth.rbac import Permission, Principal
from app.core import metrics, ratelimit
from app.core.config import settings
from app.core.db import get_session
from app.core.errors import ForbiddenError, RateLimitedError
from app.schemas import EvalDefaultsResponse, EvalRunRequest, EvalRunResponse
from app.services import eval_service, generation_service, quota_service
from app.services.eval_data import BUILTIN_CORPUS, BUILTIN_EVAL_QUESTIONS

router = APIRouter(tags=["evaluation"])

_EVAL_DASHBOARD_PAGE = Path(__file__).resolve().parent.parent / "static" / "eval-dashboard.html"


@router.get("/eval-dashboard", response_class=HTMLResponse, include_in_schema=False)
async def eval_dashboard_page():
    return HTMLResponse(_EVAL_DASHBOARD_PAGE.read_text(encoding="utf-8"))


@router.get("/eval/defaults", response_model=EvalDefaultsResponse)
async def get_eval_defaults(
    principal: Principal = Depends(require(Permission.QUERY)),
):
    return {
        "system_prompt": generation_service.SYSTEM_PROMPT,
        "corpus": [
            {"filename": doc["filename"], "chars": len(doc["content"])} for doc in BUILTIN_CORPUS
        ],
        "questions": BUILTIN_EVAL_QUESTIONS,
    }


@router.post("/eval/run", response_model=EvalRunResponse)
async def run_eval(
    payload: EvalRunRequest,
    principal: Principal = Depends(require(Permission.QUERY)),
    session: AsyncSession = Depends(get_session),
):
    if payload.use_builtin_corpus and not principal.can(Permission.DOCUMENT_CREATE):
        raise ForbiddenError(
            "Ingesting the benchmark corpus requires editor, admin, or owner role",
            details={"required": Permission.DOCUMENT_CREATE.value},
        )

    if payload.run_generation:
        if settings.rate_limit_backend != "off":
            allowed, retry_after = await ratelimit.get_limiter().hit(
                f"t{principal.tenant_id}:query", settings.rate_limit_per_minute, 60
            )
            if not allowed:
                metrics.RATE_LIMITED.labels("query").inc()
                raise RateLimitedError(
                    "Too many requests; slow down",
                    retry_after,
                    details={"scope": "query", "limit_per_minute": settings.rate_limit_per_minute},
                )
        await quota_service.reserve(session, principal.tenant_id, "queries")

    questions = (
        [q.model_dump() for q in payload.questions]
        if payload.questions
        else BUILTIN_EVAL_QUESTIONS
    )
    outcome = await eval_service.run_evaluation(
        session,
        principal,
        questions=questions,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
        top_k=payload.top_k,
        ivfflat_probes=payload.ivfflat_probes,
        max_distance=payload.max_distance,
        run_generation=payload.run_generation,
        system_prompt=payload.system_prompt,
        use_builtin_corpus=payload.use_builtin_corpus,
        document_ids=payload.document_ids,
    )
    return EvalRunResponse(
        run_name=payload.run_name,
        chunk_size=payload.chunk_size,
        chunk_overlap=payload.chunk_overlap,
        top_k=payload.top_k,
        ivfflat_probes=payload.ivfflat_probes,
        max_distance=payload.max_distance,
        run_generation=payload.run_generation,
        use_builtin_corpus=payload.use_builtin_corpus,
        scoped_document_ids=outcome["scoped_document_ids"],
        system_prompt=outcome["system_prompt"],
        summary=outcome["summary"],
        results=outcome["results"],
    )
