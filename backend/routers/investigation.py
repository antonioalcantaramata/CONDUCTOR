"""Router: violation attribution, root-cause investigation, prevention, and look-ahead."""

from __future__ import annotations

from fastapi import APIRouter

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import (
        AttributionRequest,
        InvestigateRequest,
        LookAheadRequest,
        PreventionRequest,
    )
except ImportError:
    from routers import backend_module as _mb
    from schemas import (
        AttributionRequest,
        InvestigateRequest,
        LookAheadRequest,
        PreventionRequest,
    )

router = APIRouter(tags=["investigation"])


@router.post("/api/rsa/attribution")
def violation_attribution(request: AttributionRequest):
    return _mb().violation_attribution(request)


@router.post("/api/investigate")
def investigate(request: InvestigateRequest):
    return _mb().investigate(request)


@router.post("/api/investigate/prevention")
def investigate_prevention(request: PreventionRequest):
    return _mb().investigate_prevention(request)


@router.post("/api/investigate/look_ahead")
def look_ahead(request: LookAheadRequest):
    return _mb().look_ahead(request)
