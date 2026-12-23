from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.db.session import check_database_health

router = APIRouter(tags=["system"])


@router.get("/health")
def health():
    return {"status": "ok", "service": "classroom-attendance-api"}


@router.get("/health/db")
def database_health():
    payload = check_database_health()
    status_code = 200 if payload.get("status") == "ok" else 503
    return JSONResponse(status_code=status_code, content=payload)
