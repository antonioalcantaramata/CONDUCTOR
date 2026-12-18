"""Router: Real-Time Security Assessment, historical risk, worst-case, scenario scans, probabilistic RSA."""

from __future__ import annotations

from fastapi import APIRouter

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import (
        ElementTimeseriesRequest,
        GridRequest,
        HistoricalRiskRequest,
        ProbabilisticRSARequest,
        ScanScenariosRequest,
        WorstCaseRequest,
    )
except ImportError:
    from routers import backend_module as _mb
    from schemas import (
        ElementTimeseriesRequest,
        GridRequest,
        HistoricalRiskRequest,
        ProbabilisticRSARequest,
        ScanScenariosRequest,
        WorstCaseRequest,
    )

router = APIRouter(tags=["rsa"])


@router.post("/api/grid/rsa")
def run_security_assessment(request: GridRequest):
    return _mb().run_security_assessment(request)


@router.post("/api/rsa/historical_risk")
def compute_historical_risk(request: HistoricalRiskRequest):
    return _mb().compute_historical_risk(request)


@router.post("/api/rsa/worst_case")
def worst_case_scan(request: WorstCaseRequest):
    return _mb().worst_case_scan(request)


@router.post("/api/rsa/scan_scenarios")
def scan_scenarios_endpoint(request: ScanScenariosRequest):
    return _mb().scan_scenarios_endpoint(request)


@router.post("/api/rsa/probabilistic")
def probabilistic_rsa(request: ProbabilisticRSARequest):
    return _mb().probabilistic_rsa(request)


@router.post("/api/grid/element_timeseries")
def element_timeseries_scan(request: ElementTimeseriesRequest):
    return _mb().element_timeseries_scan(request)
