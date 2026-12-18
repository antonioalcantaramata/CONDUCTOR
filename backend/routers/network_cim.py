"""Router: health, network semantics, CIM exports/links, topology, and network uploads."""

from __future__ import annotations

from fastapi import APIRouter, File, Form, UploadFile

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import (
        CimLinksRequest,
        DeclarationRequest,
        ResetActiveNetworkRequest,
        _TimeseriesRequest,
    )
except ImportError:
    from routers import backend_module as _mb
    from schemas import (
        CimLinksRequest,
        DeclarationRequest,
        ResetActiveNetworkRequest,
        _TimeseriesRequest,
    )

router = APIRouter(tags=["network-cim"])


@router.get("/")
def root():
    return _mb().root()


@router.get("/health")
def health():
    return _mb().health()


@router.get("/api/network/semantics")
def network_semantics(network: str | None = None, about: str | None = None, element: str | None = None):
    return _mb().network_semantics(network=network, about=about, element=element)


@router.get("/api/network/cim")
def network_cim(format: str = "xml", network: str | None = None):
    return _mb().network_cim(format=format, network=network)


@router.get("/api/network/cim/package")
def network_cim_package():
    return _mb().network_cim_package()


@router.get("/api/network/cim/operator")
def network_cim_operator(format: str = "xml"):
    return _mb().network_cim_operator(format=format)


@router.get("/api/network/cim/moment")
def network_cim_moment(
    network: str | None = None,
    timestamp: str | None = None,
    source: str = "measurements",
    format: str = "xml",
):
    return _mb().network_cim_moment(network=network, timestamp=timestamp, source=source, format=format)


@router.get("/api/network/cim/solved")
def network_cim_solved(
    network: str | None = None,
    timestamp: str | None = None,
    source: str = "measurements",
    format: str = "xml",
):
    return _mb().network_cim_solved(network=network, timestamp=timestamp, source=source, format=format)


@router.get("/api/network/cim/proposal")
def network_cim_proposal(network: str, format: str = "xml"):
    return _mb().network_cim_proposal(network=network, format=format)


@router.get("/api/network/cim/difference")
def network_cim_difference(network: str | None = None, format: str = "xml"):
    return _mb().network_cim_difference(network=network, format=format)


@router.post("/api/network/cim/links")
def network_cim_links(request: CimLinksRequest):
    return _mb().network_cim_links(request)


@router.get("/api/network/cim/resolve")
def network_cim_resolve(
    mrids: str = "",
    version: str | None = None,
    network: str | None = None,
    timestamp: str | None = None,
    data_source: str | None = None,
    data_key: str | None = None,
):
    return _mb().network_cim_resolve(
        mrids=mrids,
        version=version,
        network=network,
        timestamp=timestamp,
        data_source=data_source,
        data_key=data_key,
    )


@router.post("/api/network/declare")
def declare_units(request: DeclarationRequest):
    return _mb().declare_units(request)


@router.get("/api/network/resolve")
def resolve_name(name: str, network: str | None = None, kinds: str = "bus,line,trafo", facts: bool = False):
    return _mb().resolve_name(name=name, network=network, kinds=kinds, facts=facts)


@router.get("/api/network/tables")
def network_tables(network: str | None = None, tables: str = ""):
    return _mb().network_tables(network=network, tables=tables)


@router.get("/api/network/topology")
def network_topology(network: str | None = None):
    return _mb().network_topology(network=network)


@router.get("/api/grid_constants")
def get_grid_constants_endpoint():
    return _mb().get_grid_constants_endpoint()


@router.post("/api/network/upload")
def upload_network(
    file: UploadFile = File(...),
    convert_gen_to_sgen: bool = Form(True),
    tap_policy: str = Form("current"),
):
    return _mb().upload_network(file=file, convert_gen_to_sgen=convert_gen_to_sgen, tap_policy=tap_policy)


@router.post("/api/network/upload_advanced_admittance")
def upload_advanced_admittance(
    core_file: UploadFile = File(...),
    meta_file: UploadFile = File(...),
    overwrite: bool = Form(False),
):
    return _mb().upload_advanced_admittance(core_file=core_file, meta_file=meta_file, overwrite=overwrite)


@router.post("/api/network/reset_active")
def reset_active_network(request: ResetActiveNetworkRequest = ResetActiveNetworkRequest()):
    return _mb().reset_active_network(request)


@router.post("/api/network/snapshot")
def network_snapshot(request: _TimeseriesRequest = _TimeseriesRequest()):
    return _mb().network_snapshot(request)
