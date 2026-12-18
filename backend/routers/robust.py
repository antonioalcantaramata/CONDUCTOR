"""Router: robust flexibility OPF (heuristic back-off and scenario-based)."""

from __future__ import annotations

from fastapi import APIRouter

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import RobustFlexibilityRequest
except ImportError:
    from routers import backend_module as _mb
    from schemas import RobustFlexibilityRequest

router = APIRouter(tags=["robust"])


@router.post("/api/flexibility/robust")
def robust_flexibility(request: RobustFlexibilityRequest):
    return _mb().robust_flexibility(request)
