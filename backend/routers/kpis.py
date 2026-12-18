"""Router: point and over-time KPI evaluation."""

from __future__ import annotations

from fastapi import APIRouter

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import KPIOverTimeRequest, KPIRequest
except ImportError:
    from routers import backend_module as _mb
    from schemas import KPIOverTimeRequest, KPIRequest

router = APIRouter(tags=["kpis"])


@router.post("/api/kpi/evaluate")
def evaluate_kpis(request: KPIRequest):
    return _mb().evaluate_kpis(request)


@router.post("/api/kpi/over_time")
def kpis_over_time(request: KPIOverTimeRequest):
    return _mb().kpis_over_time(request)
