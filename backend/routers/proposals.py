"""Router: sandbox network proposals CRUD and network comparisons."""

from __future__ import annotations

from fastapi import APIRouter

try:
    from backend.routers import backend_module as _mb
    from backend.schemas import CompareNetworksRequest, ProposalEditRequest
except ImportError:
    from routers import backend_module as _mb
    from schemas import CompareNetworksRequest, ProposalEditRequest

router = APIRouter(tags=["proposals"])


@router.get("/api/proposals")
def list_proposals():
    return _mb().list_proposals()


@router.post("/api/proposals/edit")
def edit_proposal(request: ProposalEditRequest):
    return _mb().edit_proposal(request)


@router.delete("/api/proposals/{name}")
def discard_proposal(name: str):
    return _mb().discard_proposal(name=name)


@router.delete("/api/proposals/{name}/edits/{position}")
def remove_proposal_edit(name: str, position: int):
    return _mb().remove_proposal_edit(name=name, position=position)


@router.post("/api/proposals/compare")
def compare_networks(request: CompareNetworksRequest):
    return _mb().compare_networks(request)
