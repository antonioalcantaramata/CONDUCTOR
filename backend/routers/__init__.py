"""FastAPI APIRouter package for the CONDUCTOR backend.

Organises all HTTP routes into 9 domain routers registered onto the FastAPI app
in `main_backend.py`:
- `network_cim`: health, network semantics, CIM exports/links, topology, uploads
- `settings`: time, scenarios, assumptions, generator models, costs, names, data, EDDK
- `rsa`: real-time security assessment, historical risk, worst-case, scenarios, probabilistic
- `contingency`: N-1 single outage, N-1 sweep, contingency OPF
- `flexibility`: corrective OPF, envelope, hosting capacity, hold, security/plan over time
- `robust`: robust OPF (heuristic back-off & scenario-based)
- `kpis`: point and over-time KPI evaluation
- `investigation`: violation attribution, root-cause investigation, prevention, look-ahead
- `proposals`: sandbox proposal CRUD and network comparison
"""

from __future__ import annotations

import sys

from fastapi import FastAPI


def backend_module():
    """Return the active `main_backend` module regardless of import style."""
    mod = sys.modules.get("main_backend") or sys.modules.get("backend.main_backend")
    if mod is not None:
        return mod
    try:
        from backend import main_backend as _mod
    except ImportError:
        import main_backend as _mod
    return _mod


def register_routers(app: FastAPI) -> None:
    """Attach all 9 domain `APIRouter` instances to `app`."""
    try:
        from backend.routers import (
            contingency,
            flexibility,
            investigation,
            kpis,
            network_cim,
            proposals,
            robust,
            rsa,
            settings,
        )
    except ImportError:
        from routers import (
            contingency,
            flexibility,
            investigation,
            kpis,
            network_cim,
            proposals,
            robust,
            rsa,
            settings,
        )

    for module in (
        network_cim,
        settings,
        rsa,
        contingency,
        flexibility,
        robust,
        kpis,
        investigation,
        proposals,
    ):
        app.include_router(module.router)
