"""
app.py — Streamlit chat interface for CONDUCTOR.

Run with:
    streamlit run app.py

The UI implementation is modularised under `llm_agent/ui/`:
  - `ui/theme.py`         — brand marks, provider labels, global CSS
  - `ui/state.py`         — session state, per-rerun memoisation, cleanup helpers
  - `ui/onboarding.py`    — launch screen, provider setup/settings, native upload dialogs
  - `ui/sidebar.py`       — operating point, proposals, settings, example queries
  - `ui/evidence_card.py` — chart rendering, report HTML, staleness & evidence cards
  - `ui/advisor_panel.py` — export/context menus, advisor suggestions & discussions
  - `ui/system_tab.py`    — network map, proposal diff, CIM layer, semantics, unit models
  - `ui/data_tab.py`      — measurements/forecasts viewer, data quality, synthetic generator
  - `ui/chat_tab.py`      — conversation column, Deep Research progress, chat input & cancel
"""

from __future__ import annotations

import uuid

import streamlit as st

from agent import tools as _tools_module
from ui.advisor_panel import (
    _render_export_menu,
    _render_session_context_menu,
    run_pending_advisor,
)
from ui.chat_tab import _chat_input_fragment, render_chat_tab
from ui.data_tab import _data_tab_fragment
from ui.onboarding import _render_main_hero, _show_warm_up_note, render_launch_gate
from ui.sidebar import render_sidebar
from ui.system_tab import _system_tab_fragment
from ui.theme import _APP_ICON_PATH, _BRAND_NAME, inject_css

# ---------------------------------------------------------------------------
# Page config & CSS
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=_BRAND_NAME,
    page_icon=str(_APP_ICON_PATH),
    layout="wide",
)
inject_css()

# ---------------------------------------------------------------------------
# Launch gate (first load of session)
# ---------------------------------------------------------------------------
render_launch_gate()

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "history" not in st.session_state:
    st.session_state.history = []

_show_warm_up_note()

if "current_ts" not in st.session_state:
    ts_result = _tools_module.get_current_timestamp()
    st.session_state.current_ts = ts_result.get(
        "current_timestamp", ts_result.get("timestamp", "—")
    )

if "messages" not in st.session_state:
    st.session_state.messages = []

if "ui_conversation_id" not in st.session_state:
    st.session_state.ui_conversation_id = uuid.uuid4().hex[:12]

# Reset the per-rerun HTTP memoisation cache at the start of every script run.
st.session_state["_run_memo"] = {}

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
_export_slot, _context_slot = render_sidebar()

# ---------------------------------------------------------------------------
# Main hero + native upload/info dialogs
# ---------------------------------------------------------------------------
_render_main_hero(compact=bool(st.session_state.messages))

# ---------------------------------------------------------------------------
# Tabs: Chat | System | Data
# ---------------------------------------------------------------------------
_chat_tab, _system_tab, _data_tab = st.tabs(["Chat", "System", "Data"])

with _chat_tab:
    render_chat_tab()

with _export_slot:
    _render_export_menu()

with _context_slot:
    _render_session_context_menu()

with _system_tab:
    _system_tab_fragment()

with _data_tab:
    _data_tab_fragment()

# ---------------------------------------------------------------------------
# Pinned chat input & queued advisor requests
# ---------------------------------------------------------------------------
_chat_input_fragment()
run_pending_advisor()
