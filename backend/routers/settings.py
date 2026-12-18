"""Router: time clock, scenarios, assumptions, generator models, costs, names, data, progress, EDDK."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import (
        AdvanceTimeRequest,
        AssumptionsRequest,
        CostsRequest,
        DataSeriesRequest,
        FetchDataRequest,
        FollowMeasuredRequest,
        ForgetRequest,
        GeneratorModelRequest,
        NamesRequest,
        ScenarioRequest,
        SettingsRevertRequest,
        SyntheticPreviewRequest,
        SyntheticRequest,
    )
except ImportError:
    from routers import backend_module as _mb
    from schemas import (
        AdvanceTimeRequest,
        AssumptionsRequest,
        CostsRequest,
        DataSeriesRequest,
        FetchDataRequest,
        FollowMeasuredRequest,
        ForgetRequest,
        GeneratorModelRequest,
        NamesRequest,
        ScenarioRequest,
        SettingsRevertRequest,
        SyntheticPreviewRequest,
        SyntheticRequest,
    )

router = APIRouter(tags=["settings"])


@router.get("/api/time/current")
def get_current_time():
    return _mb().get_current_time()


@router.get("/api/time/timeline")
def get_timeline():
    return _mb().get_timeline()


@router.post("/api/time/advance")
def advance_time(request: AdvanceTimeRequest = AdvanceTimeRequest()):
    return _mb().advance_time(request)


@router.post("/api/generators/follow_measured")
def follow_measured_reactive(request: FollowMeasuredRequest):
    return _mb().follow_measured_reactive(request)


@router.get("/api/data/template")
def data_template(hours: int = 1):
    return _mb().data_template(hours=hours)


@router.get("/api/data/quality")
def data_quality():
    return _mb().data_quality()


@router.post("/api/data/series")
def data_series(request: DataSeriesRequest):
    return _mb().data_series(request)


@router.get("/api/data/synthetic")
def synthetic_data():
    return _mb().synthetic_data()


@router.post("/api/data/synthetic/preview")
def synthetic_preview(request: SyntheticPreviewRequest):
    return _mb().synthetic_preview(request)


@router.post("/api/data/synthetic")
def synthetic_generate(request: SyntheticRequest):
    return _mb().synthetic_generate(request)


@router.post("/api/data/upload")
def upload_timeseries(
    file: UploadFile = File(...),
    kind: str = Form("measurements"),
    overwrite: bool = Form(False),
):
    return _mb().upload_timeseries(file=file, kind=kind, overwrite=overwrite)


@router.get("/api/scenario")
def get_scenario():
    return _mb().get_scenario()


@router.post("/api/scenario")
def set_scenario(request: ScenarioRequest):
    return _mb().set_scenario(request)


@router.post("/api/scenario/forget")
def forget_scenario_changes(request: ForgetRequest):
    return _mb().forget_scenario_changes(request)


@router.get("/api/assumptions")
def get_assumptions():
    return _mb().get_assumptions()


@router.post("/api/assumptions")
def set_assumptions(request: AssumptionsRequest):
    return _mb().set_assumptions(request)


@router.get("/api/generators")
def get_generators():
    return _mb().get_generators()


@router.post("/api/generators")
def set_generators(request: GeneratorModelRequest):
    return _mb().set_generators(request)


@router.get("/api/costs")
def get_costs():
    return _mb().get_costs()


@router.post("/api/costs")
def set_costs(request: CostsRequest):
    return _mb().set_costs(request)


@router.get("/api/names")
def get_names():
    return _mb().get_names()


@router.post("/api/names")
def set_names(request: NamesRequest):
    return _mb().set_names(request)


@router.get("/api/settings")
def get_settings():
    return _mb().get_settings()


@router.post("/api/settings/revert")
def revert_settings(request: SettingsRevertRequest):
    return _mb().revert_settings(request)


@router.get("/api/progress/{job}")
def study_progress(job: str):
    return _mb().study_progress(job=job)


@router.post("/api/progress/cancel_active")
def cancel_active_studies():
    return _mb().cancel_study_job(job=None)


@router.post("/api/progress/{job}/cancel")
def cancel_study_progress(job: str):
    return _mb().cancel_study_job(job=job)


@router.post("/api/eddk/fetch")
def fetch_eddk_data(request: FetchDataRequest):
    return _mb().fetch_eddk_data(request)


@router.post("/api/eddk/push")
def push_eddk_data():
    return _mb().push_eddk_data()
