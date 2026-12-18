"""Router: N-1 contingency simulation, full N-1 sweep, and contingency corrective OPF."""

from __future__ import annotations

from fastapi import APIRouter

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import (
        ContingencyOptimizeRequest,
        ContingencyRequest,
        ContingencySweepRequest,
    )
except ImportError:
    from routers import backend_module as _mb
    from schemas import (
        ContingencyOptimizeRequest,
        ContingencyRequest,
        ContingencySweepRequest,
    )

router = APIRouter(tags=["contingency"])


@router.post("/api/contingency/simulate")
def simulate_contingency(request: ContingencyRequest):
    return _mb().simulate_contingency(request)


@router.post("/api/contingency/simulate_all")
def simulate_all_contingencies(request: ContingencySweepRequest):
    return _mb().simulate_all_contingencies(request)


@router.post("/api/contingency/optimize")
def optimize_contingency(request: ContingencyOptimizeRequest):
    return _mb().optimize_contingency(request)
