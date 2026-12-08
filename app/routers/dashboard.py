from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter(tags=["dashboard"])

_DASHBOARD_PAGE = Path(__file__).resolve().parent.parent / "static" / "dashboard.html"


@router.get("/dashboard", response_class=HTMLResponse, include_in_schema=False)
async def dashboard_page():
    # Served by the API so dashboard and endpoints share one origin (no CORS needed).
    return HTMLResponse(_DASHBOARD_PAGE.read_text(encoding="utf-8"))
