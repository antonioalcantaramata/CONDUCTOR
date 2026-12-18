"""Router: flexibility OPF, envelopes, hosting capacity, option hold, security & plan over time."""

from __future__ import annotations

from fastapi import APIRouter

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import (
        FlexibilityEnvelopeRequest,
        FlexibilityRequest,
        HoldOptionRequest,
        HostingCapacityRequest,
        PlanRequest,
        SecurityOverTimeRequest,
    )
except ImportError:
    from routers import backend_module as _mb
    from schemas import (
        FlexibilityEnvelopeRequest,
        FlexibilityRequest,
        HoldOptionRequest,
        HostingCapacityRequest,
        PlanRequest,
        SecurityOverTimeRequest,
    )

router = APIRouter(tags=["flexibility"])


@router.post("/api/flexibility/optimize")
def optimise_flexibility(request: FlexibilityRequest):
    return _mb().optimise_flexibility(request)


@router.post("/api/flexibility/envelope")
def compute_flexibility_envelope(request: FlexibilityEnvelopeRequest):
    return _mb().compute_flexibility_envelope(request)


@router.post("/api/flexibility/hosting_capacity")
def compute_hosting_capacity(request: HostingCapacityRequest):
    return _mb().compute_hosting_capacity(request)


@router.post("/api/flexibility/hold")
def hold_option(request: HoldOptionRequest):
    return _mb().hold_option(request)


@router.post("/api/flexibility/security_over_time")
def security_over_time(request: SecurityOverTimeRequest):
    return _mb().security_over_time(request)


@router.post("/api/flexibility/plan")
def plan_over_time(request: PlanRequest):
    return _mb().plan_over_time(request)
