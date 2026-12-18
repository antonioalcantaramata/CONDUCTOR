"""ui/onboarding.py — Launch screen, provider setup/settings, and native upload dialogs."""

from __future__ import annotations

import html
import os

import httpx
import streamlit as st

import launch_ui as _lui
from agent import catalog as _catalog
from agent import config as _cfg
from agent import model_check as _model_check
from agent import session_context as _sc
from agent import system_tables as _sys_table
from agent.config import (
    ANTHROPIC_EFFORT,
    ANTHROPIC_EFFORTS,
    ANTHROPIC_MODEL,
    GEMINI_MODEL,
    GEMINI_THINKING_LEVEL,
    GEMINI_THINKING_LEVELS,
    HTTP_TIMEOUT,
    OLLAMA_HOST,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    OLLAMA_OUTPUT_RESERVE,
    OLLAMA_TIMEOUT_S,
    OPENAI_API,
    OPENAI_APIS,
    OPENAI_BASE_URL,
    OPENAI_MODEL,
    OPENAI_REASONING_EFFORT,
    OPENAI_REASONING_EFFORTS,
)
from agent.hardware import advice as hw_advice
from agent.hardware import detect as detect_hardware
from agent.hardware import num_ctx_warning, recommended_num_ctx
from agent.providers import active_provider_name, get_provider, reset_providers
from agent.providers.ollama import probe as ollama_probe
from agent.providers.openai import OpenAIProvider as _OpenAIProvider
from agent.providers.openai import probe as openai_probe
from .state import (
    _context_in_use,
    _current_fingerprint,
    _fetch_scenarios,
    _forget_scenario,
    _invalidate_run_memo,
    _reset_conversation_state,
    _switch_scenario,
    _use_context,
)
from .theme import (
    _BRAND_CAPTION,
    _BRAND_NAME,
    _BRAND_TAGLINE,
    _ENV_PATH,
    _LOGO_PATH,
    _PROVIDER_LABELS,
    _active_model_label,
    _image_as_data_uri,
    _render_brand_block,
)

# ---------------------------------------------------------------------------
# Native Streamlit header toolbar & modals (replaces the 1,064-line st.iframe JS hack)
# ---------------------------------------------------------------------------

def _post_network_upload(file_name: str, file_bytes: bytes, *, overwrite: bool = False) -> dict:
    data = {"overwrite": "true"} if overwrite else {}
    r = httpx.post(
        f"{_cfg.BASE_URL}/api/network/upload",
        files={"file": (file_name, file_bytes)},
        data=data,
        timeout=max(HTTP_TIMEOUT, 180.0),
    )
    payload = r.json()
    if r.status_code >= 400:
        raise RuntimeError(payload.get("detail") or r.text)
    return payload


def _post_admittance_upload(
    core_name: str, core_bytes: bytes, meta_name: str, meta_bytes: bytes, *, overwrite: bool = False
) -> dict:
    data = {"overwrite": "true"} if overwrite else {}
    r = httpx.post(
        f"{_cfg.BASE_URL}/api/network/upload_advanced_admittance",
        files={
            "core_file": (core_name, core_bytes),
            "meta_file": (meta_name, meta_bytes),
        },
        data=data,
        timeout=max(HTTP_TIMEOUT, 180.0),
    )
    payload = r.json()
    if r.status_code >= 400:
        raise RuntimeError(payload.get("detail") or r.text)
    return payload


def _post_data_upload(file_name: str, file_bytes: bytes, kind: str, *, overwrite: bool = False) -> dict:
    data = {"kind": kind}
    if overwrite:
        data["overwrite"] = "true"
    r = httpx.post(
        f"{_cfg.BASE_URL}/api/data/upload",
        files={"file": (file_name, file_bytes)},
        data=data,
        timeout=max(HTTP_TIMEOUT, 180.0),
    )
    payload = r.json()
    if r.status_code >= 400:
        raise RuntimeError(payload.get("detail") or r.text)
    return payload


@st.dialog("Upload network", width="large")
def _upload_network_dialog() -> None:
    col_main, col_guide = st.columns([1.05, 1.0], gap="large")
    with col_main:
        up = st.file_uploader(
            "Network file",
            type=["json", "m", "zip"],
            key="dlg_net_file",
            help="pandapower JSON (.json), MATPOWER (.m), or CGMES/CIM archive (.zip).",
        )
        pending = st.session_state.get("_dlg_net_confirm")
        if st.button("Load network", type="primary", disabled=up is None, key="dlg_net_submit"):
            try:
                res = _post_network_upload(up.name, up.getvalue(), overwrite=False)
                if res.get("status") == "confirm_required":
                    st.session_state._dlg_net_confirm = {
                        "name": up.name,
                        "bytes": up.getvalue(),
                        "message": res.get("message", "Replace the existing uploaded network?"),
                    }
                    st.rerun()
                else:
                    st.session_state.pop("_dlg_net_confirm", None)
                    st.session_state._dlg_net_result = res
                    _reset_conversation_state()
                    _invalidate_run_memo()
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))

        if pending:
            st.warning(pending["message"])
            c1, c2 = st.columns(2)
            if c1.button("Replace network", type="primary", key="dlg_net_confirm_yes"):
                try:
                    res = _post_network_upload(pending["name"], pending["bytes"], overwrite=True)
                    st.session_state.pop("_dlg_net_confirm", None)
                    st.session_state._dlg_net_result = res
                    _reset_conversation_state()
                    _invalidate_run_memo()
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
            if c2.button("Keep existing", key="dlg_net_confirm_no"):
                st.session_state.pop("_dlg_net_confirm", None)
                st.rerun()

        res = st.session_state.get("_dlg_net_result")
        if res:
            name = res.get("network_name") or res.get("profile_name") or "Network"
            n_buses = res.get("n_buses") or len(res.get("all_buses") or [])
            st.success(f"Loaded **{name}** ({n_buses} buses).")
            active_buses = res.get("active_buses") or res.get("all_buses") or []
            if active_buses:
                ts_list = [
                    "2024-01-01 00:00:00",
                    "2024-01-01 00:15:00",
                    "2024-01-01 00:30:00",
                    "2024-01-01 00:45:00",
                ]
                csv_rows = ["timestamp,substation_name,production_mw,consumption_mw"] + [
                    f"{ts},{bus},0.0,0.0" for ts in ts_list for bus in active_buses
                ]
                st.download_button(
                    "Download example CSV for this network",
                    data="\n".join(csv_rows).encode("utf-8"),
                    file_name="example_timeseries.csv",
                    mime="text/csv",
                    key="dlg_net_dl_csv",
                )
            if st.button("Apply & close", type="primary", key="dlg_net_apply"):
                st.session_state.pop("_dlg_net_result", None)
                st.rerun()

        with st.expander("Advanced admittance tables (optional)", expanded=False):
            core_up = st.file_uploader("Core CSV", type=["csv"], key="dlg_adm_core")
            meta_up = st.file_uploader("Meta CSV", type=["csv"], key="dlg_adm_meta")
            if st.button("Upload admittance", disabled=not (core_up and meta_up), key="dlg_adm_submit"):
                try:
                    ares = _post_admittance_upload(
                        core_up.name, core_up.getvalue(), meta_up.name, meta_up.getvalue(), overwrite=True
                    )
                    summary = ares.get("summary") or {}
                    st.success(
                        f"Admittance uploaded (scalars={summary.get('n_full_scalars', '?')}, "
                        f"line outages={summary.get('n_line_outages', '?')}, "
                        f"trafo outages={summary.get('n_trafo_outages', '?')})."
                    )
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))

    with col_guide:
        st.markdown(
            "**Supported formats**\n\n"
            "- **CGMES / CIM (`.zip`)** — ENTSO-E CGMES archives (EQ, TP, SV, SSH, GL). "
            "Read natively into the semantic layer.\n"
            "- **pandapower JSON (`.json`)** — exported via `pandapower.to_json(...)`.\n"
            "- **MATPOWER (`.m`)** — standard MATPOWER case files.\n\n"
            "Uploading a network starts a fresh conversation automatically so earlier "
            "results are never mixed with the new grid."
        )


@st.dialog("Upload time-series data", width="large")
def _upload_data_dialog() -> None:
    kind_label = st.segmented_control(
        "Dataset",
        options=["Measurements", "Forecasts"],
        default="Measurements",
        key="dlg_data_kind",
    ) or "Measurements"
    kind = "measurements" if kind_label == "Measurements" else "forecasts"
    st.caption(
        "Long CSV with columns `timestamp,substation_name,production_mw,consumption_mw` "
        "(optional `production_mvar`, `consumption_mvar`)."
    )
    up = st.file_uploader(f"{kind_label} CSV", type=["csv"], key=f"dlg_data_file_{kind}")
    confirm_key = f"_dlg_data_confirm_{kind}"
    pending = st.session_state.get(confirm_key)

    if st.button(f"Load {kind_label.lower()}", type="primary", disabled=up is None, key=f"dlg_data_submit_{kind}"):
        try:
            res = _post_data_upload(up.name, up.getvalue(), kind, overwrite=False)
            if res.get("status") == "confirm_required":
                st.session_state[confirm_key] = {
                    "name": up.name,
                    "bytes": up.getvalue(),
                    "message": res.get("message", f"Replace existing {kind}?"),
                }
                st.rerun()
            else:
                st.session_state.pop(confirm_key, None)
                _invalidate_run_memo()
                st.session_state[f"_dlg_data_res_{kind}"] = res
        except Exception as exc:  # noqa: BLE001
            st.error(str(exc))

    if pending:
        st.warning(pending["message"])
        c1, c2 = st.columns(2)
        if c1.button("Replace dataset", type="primary", key=f"dlg_data_yes_{kind}"):
            try:
                res = _post_data_upload(pending["name"], pending["bytes"], kind, overwrite=True)
                st.session_state.pop(confirm_key, None)
                _invalidate_run_memo()
                st.session_state[f"_dlg_data_res_{kind}"] = res
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
        if c2.button("Keep existing", key=f"dlg_data_no_{kind}"):
            st.session_state.pop(confirm_key, None)
            st.rerun()

    res = st.session_state.get(f"_dlg_data_res_{kind}")
    if res:
        st.success(
            f"Loaded **{res.get('n_timestamps', '?')}** timestamps "
            f"(`{res.get('first_timestamp', '?')}` → `{res.get('last_timestamp', '?')}`)."
        )
        unmatched = res.get("unmatched_buses") or []
        if unmatched:
            st.warning(
                f"{len(unmatched)} bus(es) had no matching CSV row (base-case values kept): "
                + ", ".join(str(b) for b in unmatched[:15])
                + (" …" if len(unmatched) > 15 else "")
            )
        if st.button("Done", type="primary", key=f"dlg_data_done_{kind}"):
            st.session_state.pop(f"_dlg_data_res_{kind}", None)
            st.rerun()


@st.dialog("About CONDUCTOR", width="medium")
def _info_dialog() -> None:
    provider = active_provider_name()
    st.markdown(f"**Provider:** {_PROVIDER_LABELS.get(provider, provider)}")
    st.markdown(f"**Model:** `{_active_model_label()}`")
    st.markdown(f"**Backend:** `{_cfg.BASE_URL}`")
    st.divider()
    st.markdown(
        "**What CONDUCTOR runs**\n"
        "- **Security & N-1** — AC power-flow RSA, single & full N-1 contingency screens.\n"
        "- **Flexibility & OPF** — deterministic, multi-option, near-optimal, N-1 SCOPF, and robust AC OPF.\n"
        "- **Risk, Hosting & Attribution** — Monte Carlo LHS, historical risk, hosting capacity, Shapley causal investigation.\n"
        "- **What-if Proposals** — non-destructive grid edits in a CIM-backed sandbox.\n"
        "- **Solver-grounded Verification** — every figure is traced to a solver payload and checked."
    )


def _render_main_hero(compact: bool = False) -> None:
    logo_uri = _image_as_data_uri(_LOGO_PATH)
    shell = "conductor-hero-shell conductor-hero-compact" if compact else "conductor-hero-shell"
    col_brand, col_actions = st.columns([0.68, 0.32], vertical_alignment="center")
    with col_brand:
        st.markdown(
            f"""
            <div id="conductor-hero" class="{shell}">
                <div class="conductor-brand">
                    <img src="{logo_uri}" alt="{_BRAND_NAME} logo" style="width:150px;" />
                    <div class="conductor-brand-text">
                        <h1 class="conductor-brand-title">{_BRAND_NAME}</h1>
                        <p class="conductor-brand-tagline">{_BRAND_TAGLINE}</p>
                    </div>
                </div>
                <p class="conductor-brand-support">
                    Ask about security, contingencies, risk, flexibility or hosting capacity — or try a change to
                    the grid and compare it with today. CONDUCTOR runs the studies, and every figure comes from a solver
                    and is traced; the advisor beside the conversation helps you think results through.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_actions:
        with st.container(horizontal=True, horizontal_alignment="right", gap="small", key="conductor_header_actions"):
            if st.button("Upload Network", icon=":material/hub:", type="tertiary", key="hdr_upload_net"):
                _upload_network_dialog()
            if st.button("Upload Data", icon=":material/upload_file:", type="tertiary", key="hdr_upload_data"):
                _upload_data_dialog()
            if st.button("Info", icon=":material/info:", type="tertiary", key="hdr_info"):
                _info_dialog()


def _write_env(updates: dict[str, str]) -> None:
    """Merge key=value pairs into .env, preserving unrelated lines and comments."""
    lines = _ENV_PATH.read_text(encoding="utf-8").splitlines() if _ENV_PATH.exists() else []
    remaining = dict(updates)

    merged = []
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line else ""
        if key in remaining:
            merged.append(f"{key}={remaining.pop(key)}")
        else:
            merged.append(line)
    merged.extend(f"{k}={v}" for k, v in remaining.items())

    _ENV_PATH.write_text("\n".join(merged) + "\n", encoding="utf-8")
    # Inject into the running process so the change takes effect on the next rerun.
    os.environ.update(updates)
    reset_providers()


def _has_api_key() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY", "").strip())


def _provider_configured(provider: str) -> bool:
    """Whether `provider` already has what it needs, so starting is one click."""
    if provider == "ollama":
        return bool(os.environ.get("OLLAMA_MODEL", "").strip())
    if provider == "openai":
        return bool(os.environ.get("OPENAI_API_KEY", "").strip())
    if provider == "anthropic":
        return bool(os.environ.get("ANTHROPIC_API_KEY", "").strip())
    if provider in _lui.COMPAT:
        key_env = next(o for o in _catalog.options() if o.provider == provider)["key_env"]
        return bool(os.environ.get(key_env, "").strip())
    return _has_api_key()


def _launch_env() -> dict:
    """What the launch screen's tier, option and model choice set on Start:
    LLM_PROVIDER plus the tier variable and the chosen model."""
    return dict(st.session_state.get("_launch_env") or {})


def _launch_option_for(provider: str):
    """The launch screen's chosen option when it is this provider's, else
    this provider's first option — for its "Get started" steps."""
    chosen = st.session_state.get("_launch_option")
    try:
        option = _catalog.option(chosen) if chosen else None
    except KeyError:
        option = None
    if option is None or option.provider != provider:
        option = next(o for o in _catalog.options() if o.provider == provider)
    return option


def _render_google_setup() -> None:
    _lui.setup_steps(_launch_option_for("google"))
    with st.form("api_key_setup"):
        key_input = st.text_input(
            "Gemini API Key",
            type="password",
            placeholder="AIzaSy…",
            help="Your key is saved locally to .env and never sent anywhere else.",
        )
        thinking = _gemini_thinking_picker(key="setup_gemini_thinking")
        submitted = st.form_submit_button("Save & Start", type="primary", width="stretch")

    if submitted:
        key = key_input.strip()
        mc = _model_check.check("google", api_key=key) if key else None
        if not key:
            st.error("Please paste a valid API key before continuing.")
        elif mc is not None and mc.status == _model_check.KEY_REJECTED:
            # No model field on this form: a missing model is reported on the
            # next screen, where it can be changed. Only a bad key stops here.
            st.error(_model_problem_text(mc))
        else:
            _write_env({
                "LLM_PROVIDER": "google",
                **_launch_env(),
                "GEMINI_API_KEY": key,
                "GEMINI_THINKING_LEVEL": thinking,
            })
            st.session_state._launched = True
            st.success("API key saved! Starting the assistant…")
            st.rerun()


_GEMINI_DEFAULT_LABEL = "model default"


def _gemini_thinking_picker(*, key: str) -> str:
    """Gemini reasoning choice. Returns "" for the model's own budget.

    Gemini's ladder has four rungs to OpenAI's five, and an extra "leave it to
    the model" position that OpenAI has no equivalent for — so this is spelled
    out separately rather than forced onto a shared scale.
    """
    options = [_GEMINI_DEFAULT_LABEL, *GEMINI_THINKING_LEVELS]
    raw = os.environ.get("GEMINI_THINKING_LEVEL")
    current = (GEMINI_THINKING_LEVEL if raw is None else raw).strip().lower()
    value = current if current in GEMINI_THINKING_LEVELS else _GEMINI_DEFAULT_LABEL
    picked = st.select_slider(
        "Reasoning",
        options=options,
        value=value,
        key=key,
        help="Gemini reasons by default at a budget it chooses. Pin a level to "
             "trade answer quality against speed and cost. Models that predate "
             "thinking levels ignore this.",
    )
    return "" if picked == _GEMINI_DEFAULT_LABEL else picked


def _openai_effort_picker(*, key: str) -> str:
    """Reasoning-effort choice, shared by the setup and settings screens."""
    options = list(OPENAI_REASONING_EFFORTS)
    current = (os.environ.get("OPENAI_REASONING_EFFORT") or OPENAI_REASONING_EFFORT)
    index = options.index(current) if current in options else options.index("medium")
    return st.select_slider(
        "Reasoning effort",
        options=options,
        value=options[index],
        key=key,
        help="How hard the model thinks before answering. A turn plans several "
             "tool calls and then reasons over the results, so lowering this "
             "trades answer quality for speed and cost. Ignored by models that "
             "do not reason.",
    )


def _anthropic_effort_picker(*, key: str) -> str:
    """Effort choice, shared by the setup and settings screens.

    Anthropic's ladder has no "none" rung — thinking is adaptive and effort
    sets its depth — so this starts at `low` where the OpenAI picker starts at
    `none`. Forcing both onto one scale would misrepresent either.
    """
    options = list(ANTHROPIC_EFFORTS)
    current = (os.environ.get("ANTHROPIC_EFFORT") or ANTHROPIC_EFFORT)
    index = options.index(current) if current in options else options.index("medium")
    return st.select_slider(
        "Effort",
        options=options,
        value=options[index],
        key=key,
        help="How hard the model thinks before answering. A turn plans several "
             "tool calls and then reasons over the results, so lowering this "
             "trades answer quality for speed and cost. `max` earns its cost "
             "only on hard problems.",
    )


def _render_anthropic_setup() -> None:
    _lui.setup_steps(_launch_option_for("anthropic"))
    with st.form("anthropic_setup"):
        key_input = st.text_input(
            "Anthropic API key",
            type="password",
            placeholder="sk-ant-…",
            help="Your key is saved locally to .env and never sent anywhere else.",
        )
        model_input = st.text_input(
            "Model",
            value=os.environ.get("ANTHROPIC_MODEL") or ANTHROPIC_MODEL,
            help="Must support tool calling — CONDUCTOR drives the grid entirely "
                 "through tools.",
        )
        effort = _anthropic_effort_picker(key="setup_anthropic_effort")
        submitted = st.form_submit_button(
            "Save & Start", type="primary", width="stretch"
        )

    if not submitted:
        return

    key = key_input.strip()
    if not key:
        st.error("Please paste a valid API key before continuing.")
        return

    # Same reason as the OpenAI setup: a typo or a retired model is otherwise
    # only discovered on the first question.
    if _model_rejected("anthropic", model_input.strip() or ANTHROPIC_MODEL, api_key=key):
        return

    _write_env({
        "LLM_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": key,
        "ANTHROPIC_MODEL": model_input.strip() or ANTHROPIC_MODEL,
        "ANTHROPIC_EFFORT": effort,
    })
    os.environ.update({
        "LLM_PROVIDER": "anthropic",
        "ANTHROPIC_API_KEY": key,
        "ANTHROPIC_MODEL": model_input.strip() or ANTHROPIC_MODEL,
        "ANTHROPIC_EFFORT": effort,
    })
    reset_providers()
    st.session_state._launched = True
    st.rerun()


def _render_anthropic_settings(*, key_prefix: str) -> bool:
    """Anthropic options, editable at any time. Returns True if saved."""
    with st.form(f"{key_prefix}_anthropic_settings"):
        model = st.text_input(
            "Model",
            value=os.environ.get("ANTHROPIC_MODEL") or ANTHROPIC_MODEL,
            help="Must support tool calling.",
        )
        key = st.text_input(
            "API key (leave blank to keep the current one)",
            type="password", placeholder="sk-ant-…",
        )
        effort = _anthropic_effort_picker(key=f"{key_prefix}_anthropic_effort")
        thinking = st.checkbox(
            "Adaptive thinking",
            value=(os.environ.get("ANTHROPIC_THINKING", "1").strip().lower()
                   not in ("0", "false", "no")),
            key=f"{key_prefix}_anthropic_thinking",
            help="The model decides when and how much to think, with the effort "
                 "above setting the depth. Turning it off is only accepted at "
                 "effort `high` or below, and is rarely worth it — lowering the "
                 "effort is the better way to spend less.",
        )
        if st.form_submit_button("Save settings", type="primary", width="stretch"):
            updates = {
                "LLM_PROVIDER": "anthropic",
                "ANTHROPIC_MODEL": model.strip() or ANTHROPIC_MODEL,
                "ANTHROPIC_EFFORT": effort,
                "ANTHROPIC_THINKING": "1" if thinking else "0",
            }
            if key.strip():
                updates["ANTHROPIC_API_KEY"] = key.strip()
            if _model_rejected("anthropic", updates["ANTHROPIC_MODEL"],
                               api_key=key.strip() or None):
                return False
            _write_env(updates)
            return True
    return False


def _render_openai_setup() -> None:
    _lui.setup_steps(_launch_option_for("openai"))
    with st.form("openai_setup"):
        key_input = st.text_input(
            "OpenAI API key",
            type="password",
            placeholder="sk-…",
            help="Your key is saved locally to .env and never sent anywhere else.",
        )
        model_input = st.text_input(
            "Model",
            value=os.environ.get("OPENAI_MODEL") or OPENAI_MODEL,
            help="Must support tool calling — CONDUCTOR drives the grid entirely "
                 "through tools.",
        )
        effort = _openai_effort_picker(key="setup_openai_effort")
        # Here rather than only in Model settings: the probe below runs against
        # this URL, so without it a key for a compatible provider is checked
        # against OpenAI's own endpoint and rejected before the app ever starts.
        base_url_input = st.text_input(
            "Base URL",
            value=os.environ.get("OPENAI_BASE_URL") or OPENAI_BASE_URL,
            help="Leave as-is for OpenAI. Change it to use another provider "
                 "speaking the same dialect — Kimi, DeepSeek, Qwen, Groq, "
                 "OpenRouter, Azure OpenAI, or a local vLLM server.",
        )
        submitted = st.form_submit_button(
            "Save & Start", type="primary", width="stretch"
        )

    if not submitted:
        return

    key = key_input.strip()
    if not key:
        st.error("Please paste a valid API key before continuing.")
        return

    base_url = base_url_input.strip() or OPENAI_BASE_URL

    # Check the key and the model now rather than letting the first question
    # fail: a typo here is otherwise only discovered mid-conversation.
    info = openai_probe(api_key=key, base_url=base_url)
    if not info["reachable"]:
        st.error(info["error"] or f"Could not reach `{base_url}` with that key.")
        return
    if info["models"] and model_input.strip() not in info["models"]:
        st.error(
            f"This key cannot reach `{model_input.strip()}`. "
            f"Available: {', '.join(info['models'][:15])}"
        )
        return

    _write_env({
        "LLM_PROVIDER": "openai",
        "OPENAI_API_KEY": key,
        "OPENAI_MODEL": model_input.strip(),
        "OPENAI_REASONING_EFFORT": effort,
        "OPENAI_BASE_URL": base_url,
    })
    st.session_state._launched = True
    st.success("API key saved! Starting the assistant…")
    st.rerun()


def _render_openai_settings(*, key_prefix: str) -> bool:
    """OpenAI options, editable at any time. Returns True if saved."""
    with st.form(f"{key_prefix}_openai_settings"):
        model = st.text_input(
            "Model",
            value=os.environ.get("OPENAI_MODEL") or OPENAI_MODEL,
            help="Must support tool calling.",
        )
        key = st.text_input(
            "API key (leave blank to keep the current one)",
            type="password", placeholder="sk-…",
        )
        effort = _openai_effort_picker(key=f"{key_prefix}_openai_effort")
        api = st.selectbox(
            "Endpoint",
            options=list(OPENAI_APIS),
            index=list(OPENAI_APIS).index(
                (os.environ.get("OPENAI_API") or OPENAI_API)
                if (os.environ.get("OPENAI_API") or OPENAI_API) in OPENAI_APIS
                else "auto"
            ),
            format_func=lambda a: {
                "auto": "auto — Responses when reasoning is on",
                "chat": "chat/completions",
                "responses": "responses",
            }.get(a, a),
            key=f"{key_prefix}_openai_api",
            help="Newer reasoning models refuse function tools together with "
                 "reasoning on chat/completions, and CONDUCTOR uses tools on "
                 "every turn — so reasoning needs /v1/responses. Most "
                 "OpenAI-compatible servers implement only chat/completions.",
        )
        base_url = st.text_input(
            "Base URL",
            value=os.environ.get("OPENAI_BASE_URL") or OPENAI_BASE_URL,
            help="Change this to use any OpenAI-compatible endpoint — Kimi, "
                 "DeepSeek, Qwen, Groq, OpenRouter, Azure OpenAI, a local "
                 "vLLM server.",
        )
        if st.form_submit_button("Save settings", type="primary", width="stretch"):
            updates = {
                "LLM_PROVIDER": "openai",
                "OPENAI_MODEL": model.strip(),
                "OPENAI_REASONING_EFFORT": effort,
                "OPENAI_API": api,
                "OPENAI_BASE_URL": base_url.strip() or OPENAI_BASE_URL,
            }
            if key.strip():
                updates["OPENAI_API_KEY"] = key.strip()
            if _model_rejected("openai", model.strip(), api_key=key.strip() or None,
                               base_url=base_url.strip() or OPENAI_BASE_URL):
                return False
            _write_env(updates)
            return True
    return False


def _prompt_token_estimate() -> int:
    """Roughly how many tokens the system prompt and tool schemas occupy —
    the same figure the launch screen's cards use (launch_ui.overhead_tokens)."""
    return _lui.overhead_tokens()


def _render_ollama_settings(*, key_prefix: str) -> bool:
    """
    Every Ollama option, editable at any time. Returns True if saved.

    Sizing guidance is derived from the detected machine rather than hard-coded,
    since what is generous on a workstation is impossible on a small laptop.
    """
    hw = detect_hardware()
    required = _prompt_token_estimate()
    current_ctx = int(os.environ.get("OLLAMA_NUM_CTX") or OLLAMA_NUM_CTX)

    for note in hw_advice(hw):
        st.caption(note)

    info = ollama_probe()
    installed = [m["name"] for m in info["models"] if m["tools"] is not False]
    if not installed:
        installed = [os.environ.get("OLLAMA_MODEL") or ""]
    current_model = os.environ.get("OLLAMA_MODEL") or installed[0]

    with st.form(f"{key_prefix}_ollama_settings"):
        model = st.selectbox(
            "Model",
            options=installed,
            index=installed.index(current_model) if current_model in installed else 0,
        )

        suggested = recommended_num_ctx(hw, required)
        num_ctx = st.number_input(
            f"Context window — prompt needs ~{required:,} tokens, suggested {suggested:,}",
            min_value=4096, max_value=1_048_576, value=current_ctx, step=4096,
            help=(
                "Ollama defaults to ~4096 and silently discards anything beyond the "
                "window, dropping the system prompt first. CONDUCTOR refuses "
                "over-long prompts instead. Larger windows use more memory but, "
                "measured, do not slow processing down."
            ),
        )
        warning = num_ctx_warning(int(num_ctx), required, hw)
        if warning:
            st.warning(warning)

        col_a, col_b = st.columns(2)
        with col_a:
            keep_alive = st.text_input(
                "Keep model loaded for",
                value=os.environ.get("OLLAMA_KEEP_ALIVE") or OLLAMA_KEEP_ALIVE,
                help=(
                    "How long Ollama keeps the model and its prompt cache in memory. "
                    "The cache is what makes questions after the first one fast, so "
                    "short values make every question pay the full startup cost."
                ),
            )
            think_default = (os.environ.get("OLLAMA_THINK", "true").lower() == "true")
            think = st.checkbox(
                "Allow the model to reason before answering",
                value=think_default,
                help=(
                    "On by default, matching the hosted path — Gemini also reasons, "
                    "it just doesn't show the trace. Turning this off trades answer "
                    "quality for speed."
                ),
            )
        with col_b:
            timeout_s = st.number_input(
                "Request timeout (s)",
                min_value=30, max_value=3600,
                value=int(float(os.environ.get("OLLAMA_TIMEOUT_S") or OLLAMA_TIMEOUT_S)),
                step=30,
                help="Local generation is slow, especially while the model loads.",
            )
            output_reserve = st.number_input(
                "Tokens reserved for the reply",
                min_value=512, max_value=32768,
                value=int(os.environ.get("OLLAMA_OUTPUT_RESERVE") or OLLAMA_OUTPUT_RESERVE),
                step=512,
                help="Held back from the context window so the answer has room.",
            )

        host = st.text_input(
            "Ollama host",
            value=os.environ.get("OLLAMA_HOST") or OLLAMA_HOST,
        )

        if st.form_submit_button("Save settings", type="primary", width="stretch"):
            _write_env({
                "LLM_PROVIDER": "ollama",
                "OLLAMA_MODEL": model,
                "OLLAMA_NUM_CTX": str(int(num_ctx)),
                "OLLAMA_KEEP_ALIVE": keep_alive.strip(),
                "OLLAMA_THINK": "true" if think else "false",
                "OLLAMA_TIMEOUT_S": str(int(timeout_s)),
                "OLLAMA_OUTPUT_RESERVE": str(int(output_reserve)),
                "OLLAMA_HOST": host.strip(),
            })
            return True
    return False


def _render_google_settings(*, key_prefix: str) -> bool:
    """Gemini options, editable at any time. Returns True if saved."""
    with st.form(f"{key_prefix}_google_settings"):
        tiers = ("free", "paid")
        current_tier = (os.environ.get("GEMINI_TIER") or "free").strip().lower()
        tier = st.radio("Tier", tiers, index=tiers.index(current_tier) if current_tier in tiers else 0,
                        horizontal=True, key=f"{key_prefix}_gemini_tier",
                        help="Free: per-model daily quotas, with the fallback chain when one is spent. "
                             "Paid: limited by your plan.")
        model = st.text_input(
            "Model",
            value=os.environ.get("GEMINI_MODEL") or GEMINI_MODEL,
            help="Free-tier Gemma models cap input well below this agent's "
                 "per-call overhead; a Flash model is the safe choice.",
        )
        thinking = _gemini_thinking_picker(key=f"{key_prefix}_gemini_thinking")
        key = st.text_input(
            "API key (leave blank to keep the current one)",
            type="password", placeholder="AIzaSy…",
        )
        if st.form_submit_button("Save settings", type="primary", width="stretch"):
            updates = {
                "LLM_PROVIDER": "google",
                "GEMINI_TIER": tier,
                "GEMINI_MODEL": model.strip(),
                "GEMINI_THINKING_LEVEL": thinking,
            }
            if key.strip():
                updates["GEMINI_API_KEY"] = key.strip()
            if _model_rejected("google", model.strip() or GEMINI_MODEL,
                               api_key=key.strip() or None):
                return False
            _write_env(updates)
            return True
    return False


def _warm_up_if_needed() -> None:
    """
    Pay the cold-start cost here, with an explanation, rather than inside the
    user's first question.

    The outcome is stashed in session_state rather than rendered directly: this
    runs immediately before `st.rerun()`, which discards anything written here.
    """
    if active_provider_name() != "ollama":
        return
    provider = get_provider()
    if not hasattr(provider, "warm_up"):
        return

    from agent.system_prompt import get_system_prompt
    from agent.tool_schemas import TOOLS

    # Always warm up rather than asking whether it's needed. `/api/ps` reports
    # Ollama's keep_alive bookkeeping, not real residency — it still claims a
    # model is loaded after the weights have been evicted — so skipping on its
    # word produced a confident "already loaded" that was simply false. Warming
    # an already-warm model costs ~0.5s (measured), which is not worth a lie.
    with st.spinner(
        f"Preparing `{provider.model}`. If the model needs loading this can take "
        "several minutes; if it is already in memory it will be quick. Questions "
        "after this are much faster."
    ):
        elapsed, error = provider.warm_up(TOOLS, get_system_prompt())

    if error:
        st.session_state._warm_up_note = (
            "warning",
            f"Warm-up did not complete ({error}). Your first question will be "
            "slow, but it will still work.",
        )
    elif elapsed < 5:
        # Fast means the prefix was genuinely cached — the elapsed time is the
        # evidence, unlike anything the server claims about residency.
        st.session_state._warm_up_note = (
            "info", f"`{provider.model}` was already warm ({elapsed:.1f}s)."
        )
    else:
        st.session_state._warm_up_note = (
            "success", f"Model loaded and ready in {elapsed:.0f}s."
        )


def _show_warm_up_note() -> None:
    """Render the warm-up outcome once, after the rerun that followed it."""
    note = st.session_state.pop("_warm_up_note", None)
    if not note:
        return
    level, message = note
    {"success": st.success, "warning": st.warning, "info": st.caption}[level](message)


def _render_ollama_setup() -> None:
    st.markdown(
        """
        #### Local model via Ollama

        Runs entirely on this machine — no API key, and no grid data leaves it.
        """
    )

    info = ollama_probe()

    if not info["reachable"]:
        st.error(
            f"Cannot reach Ollama at `{os.environ.get('OLLAMA_HOST', 'http://localhost:11434')}`."
        )
        st.markdown(
            "Install it from [ollama.com](https://ollama.com/download), then start it:\n\n"
            "```\nollama serve\n```"
        )
        if st.button("Check again", width="stretch"):
            st.rerun()
        return

    st.success(f"Ollama {info['version']} is running.")

    tool_models = [m for m in info["models"] if m["tools"] is not False]
    if not tool_models:
        if info["models"]:
            st.warning(
                "None of the installed models support tool calling. CONDUCTOR drives "
                "the grid entirely through tools, so it needs one that does."
            )
        else:
            st.warning("No models are installed yet.")
        st.markdown(
            "Pull a tool-capable model, for example:\n\n"
            "```\nollama pull gemma4:12b-mlx\n```\n\n"
            "On Apple Silicon the `-mlx` tags run noticeably faster."
        )
        if st.button("Check again", width="stretch"):
            st.rerun()
        return

    def _label(model: dict) -> str:
        caveat = "" if model["tools"] else "  ⚠︎ tool support unconfirmed"
        return f"{model['name']}  ({model['size_gb']} GB){caveat}"

    with st.form("ollama_setup"):
        choice = st.selectbox(
            "Model",
            options=[m["name"] for m in tool_models],
            format_func=lambda n: _label(next(m for m in tool_models if m["name"] == n)),
        )
        num_ctx = st.number_input(
            "Context window (num_ctx)",
            min_value=8192,
            max_value=1_048_576,
            value=int(os.environ.get("OLLAMA_NUM_CTX", OLLAMA_NUM_CTX)),
            step=8192,
            help=(
                "This agent's system prompt and tool schemas are ~28k tokens before "
                "any conversation. Ollama defaults to ~4096 and silently discards "
                "anything beyond the window, so this must be set generously. Larger "
                "windows use more memory."
            ),
        )
        submitted = st.form_submit_button("Save & Start", type="primary", width="stretch")

    if submitted:
        _write_env({
            "LLM_PROVIDER": "ollama",
            "OLLAMA_MODEL": choice,
            "OLLAMA_NUM_CTX": str(int(num_ctx)),
        })
        st.session_state._launched = True
        st.success(f"Using {choice}. Starting the assistant…")
        st.rerun()


# One entry per backend, so adding a provider means adding its two screens and
# a row here rather than editing every if/else that names a backend.
_SETUP_RENDERERS = {
    "google": _render_google_setup,
    "openai": _render_openai_setup,
    "anthropic": _render_anthropic_setup,
    "ollama": _render_ollama_setup,
}
_SETTINGS_RENDERERS = {
    "google": _render_google_settings,
    "openai": _render_openai_settings,
    "anthropic": _render_anthropic_settings,
    "ollama": _render_ollama_settings,
    # OpenRouter, NVIDIA Build, DeepSeek: tier, model, key (launch_ui.py).
    **{p: (lambda p: lambda *, key_prefix: _lui.compat_settings(p, key_prefix, _write_env))(p)
       for p in _lui.COMPAT},
}


# ---------------------------------------------------------------------------
# Model check — does the configured model still exist?
#
# Hosted providers retire models on their own schedule, and a `.env` written
# months ago pins whatever was current then. Asking the provider before the
# app starts turns "the first question fails" into a message on this screen.
# The check never changes the model; see `agent/model_check.py`.
# ---------------------------------------------------------------------------

_CHECKED_PROVIDERS = ("openai", "anthropic", "google")


def _model_check_key(provider: str) -> tuple:
    """What a check result depends on, so a changed setting is re-checked."""
    if provider == "openai":
        model = _launch_env().get("OPENAI_MODEL") or os.environ.get("OPENAI_MODEL") or OPENAI_MODEL
        key = os.environ.get("OPENAI_API_KEY", "")
        where = os.environ.get("OPENAI_BASE_URL") or OPENAI_BASE_URL
    elif provider == "anthropic":
        model = _launch_env().get("ANTHROPIC_MODEL") or os.environ.get("ANTHROPIC_MODEL") or ANTHROPIC_MODEL
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        where = os.environ.get("ANTHROPIC_BASE_URL", "")
    else:
        model = _launch_env().get("GEMINI_MODEL") or os.environ.get("GEMINI_MODEL") or GEMINI_MODEL
        key = os.environ.get("GEMINI_API_KEY", "")
        where = ""
    return (provider, model, key[-6:], where)


def _cached_model_check(provider: str):
    """One check per configuration per browser session — not one per rerun."""
    cache = st.session_state.setdefault("_model_checks", {})
    key = _model_check_key(provider)
    if key not in cache:
        with st.spinner("Checking the model with the provider…"):
            cache[key] = _model_check.check(provider, key[1])
    return cache[key]


def _model_problem_text(mc) -> str:
    if mc.status == _model_check.KEY_REJECTED:
        return f"**The API key was not accepted.** {mc.message}"
    text = (f"**`{mc.model}` is not available** — the provider may have retired "
            "it, or this key cannot use it. Starting now would fail on the first "
            "question.")
    if mc.alternatives:
        text += ("\n\nAvailable instead (same family first): "
                 + ", ".join(f"`{a}`" for a in mc.alternatives) + ".")
    return text + "\n\nPick another model under **Change settings**."


def _model_rejected(provider: str, model: str, **kwargs) -> bool:
    """Check a model before saving it. True — and an error shown — if it
    cannot be used. A check that cannot reach the provider does not block."""
    mc = _model_check.check(provider, model, **kwargs)
    if mc is not None and mc.blocks_start:
        st.error(_model_problem_text(mc))
        return True
    return False



def _privacy_reminder() -> None:
    """A one-time reminder when the operator's own network (Resume) is studied
    on a free or trial cloud option: those tiers are meant for sample networks."""
    try:
        option = _catalog.option(_catalog.active_option_id())
    except Exception:  # noqa: BLE001
        return
    if not option.is_cloud_free:
        return
    scenario = _fetch_scenarios() or {}
    if scenario.get("current") != "resume":
        return
    ack = f"{option.id}|resume"
    if st.session_state.get("_privacy_ack") == ack:
        return
    with st.container(border=True, key="privacy_reminder"):
        st.warning(f"**Your own network on a free tier ({option['display_name']}).** "
                   f"{option['data_policy_summary']} {_catalog.catalog()['free_tier_notice']}")
        if st.button("Got it", key="privacy_ack"):
            st.session_state._privacy_ack = ack
            st.rerun()



def _render_context_choice(key: str) -> None:
    """Continue from an earlier session: the ones saved for this network,
    newest first, or a file. Never chosen for the operator — "ask on load"."""
    fingerprint = _current_fingerprint()
    saved = _sc.saved_for(fingerprint) if fingerprint else []
    in_use = _context_in_use()
    if saved:
        labels = {"": "Start without it", **{c.path: c.label() for c in saved}}
        widget = f"ctx_pick_{key}"
        if st.session_state.get(widget) not in labels:
            st.session_state[widget] = in_use.path if in_use and in_use.path in labels else ""

        def _picked() -> None:
            chosen = st.session_state[widget]
            _use_context(next((c for c in saved if c.path == chosen), None), "saved")

        st.radio("Continue from an earlier session on this network?", list(labels), key=widget,
                 format_func=labels.get, on_change=_picked,
                 help="What that session asked, found and decided — written by CONDUCTOR, with the model's "
                      "summary on top if one was asked for. Both agents get it as background; its figures "
                      "are rerun before being stated as current.")
    with st.expander("Load a context file", icon=":material/upload_file:"):
        upload = st.file_uploader("A context file", type=["md"], key=f"ctx_file_{key}",
                                  label_visibility="collapsed", help="A file saved with *Session context → Save*.")
    if upload is not None and st.session_state.get(f"_ctx_file_seen_{key}") != upload.file_id:
        st.session_state[f"_ctx_file_seen_{key}"] = upload.file_id
        try:
            ctx = _sc.parse(upload.getvalue().decode("utf-8", errors="replace"), path=upload.name)
            _use_context(ctx, "file")
            in_use = ctx
        except _sc.ContextError as exc:
            st.warning(str(exc))
    if in_use is not None:
        other = fingerprint and in_use.fingerprint and in_use.fingerprint != fingerprint
        st.markdown(f"<div class='conductor-criteria'>📄 Continuing from the session of {html.escape(in_use.label())}"
                    + (f" — written for <b>{html.escape(in_use.network or 'another network')}</b>, not the one "
                       "loaded now" if other else "") + "</div>", unsafe_allow_html=True)


def _render_scenario_picker(*, key: str, immediate: bool) -> None:
    """Resume or a demo. On the launch screen a choice loads at once; in the
    sidebar it waits for Load (it starts a new conversation)."""
    data = _fetch_scenarios()
    error = st.session_state.pop("_scenario_error", None)
    if error:
        st.warning(error)
    if data is None:
        st.caption("The backend is not responding, so the scenario cannot be chosen yet.")
        return
    options = {o["name"]: o for o in data["options"]}
    names = list(options)
    widget = f"scenario_{key}"
    if st.session_state.get(widget) not in names:
        st.session_state[widget] = data["current"]

    def _on_change() -> None:
        chosen = st.session_state[widget]
        if not options[chosen]["available"]:
            st.session_state._scenario_error = options[chosen]["description"]
            st.session_state[widget] = data["current"]
        elif immediate and chosen != data["current"]:
            _switch_scenario(chosen)

    def _caption(n: str) -> str:
        kept = _sys_table.kept_line(options[n].get("kept"))
        return options[n]["description"] + (f"  \n🗂 {kept}." if kept else "")

    # On the launch screen the options are short labels and the chosen one is described below them: the same
    # words, without four paragraphs to read before choosing. The sidebar keeps every description in view.
    compact = key == "launch"
    st.radio("Scenario", names, key=widget, format_func=lambda n: options[n]["label"], label_visibility="collapsed",
             captions=None if compact else [_caption(n) for n in names], on_change=_on_change)
    chosen_now = st.session_state[widget]
    if compact and chosen_now in options:
        with st.container(border=True, key="launch_scenario_card"):
            st.caption(_caption(chosen_now))
    if options.get(chosen_now, {}).get("kept"):
        with st.popover("Start fresh", icon=":material/restart_alt:", type="tertiary"):
            st.markdown(f"Clear what is saved for **{options[chosen_now]['label']}**: "
                        f"{_sys_table.kept_line(options[chosen_now]['kept']).split(': ', 1)[-1]}.")
            st.caption("Names, costs, unit models and the load power factor go back to the network as loaded, "
                       "and its proposals are discarded. Networks shared by two scenarios (the two demos) are "
                       "cleared for both. This cannot be undone.")
            if st.button("Clear and start fresh", key=f"{widget}_forget", type="primary"):
                _forget_scenario(chosen_now)
    if not immediate:
        chosen = st.session_state[widget]
        st.button("Load", key=f"{widget}_load", type="primary", width="stretch",
                  disabled=chosen == data["current"] or not options[chosen]["available"],
                  help="Loads it now and starts a new conversation.", on_click=_switch_scenario, args=(chosen,))
        st.caption(f"Loaded now: **{data['label']}**. Demos never replace your uploads.")


_NETWORK_FORMATS = ["m", "json", "xlsx", "uct", "zip"]


def _render_launch_upload() -> None:
    """Upload a network from the launch screen, before Start: it is loaded at
    once and becomes what Resume loads, so a first visit is not forced through
    a demo. The same upload as the header's Upload Network (same backend call
    and options); data are uploaded later, from the header."""
    data = _fetch_scenarios() or {}
    resume = next((o for o in data.get("options") or [] if o["name"] == "resume"), {})
    note = st.session_state.pop("_launch_upload_note", None)
    if note:
        st.success(note)
    with st.expander("Upload your own network", icon=":material/upload:", expanded=not resume.get("available")):
        file = st.file_uploader(
            "Network file", type=_NETWORK_FORMATS, key="launch_net_file", label_visibility="collapsed",
            help="MATPOWER (.m), pandapower JSON or Excel (.json, .xlsx), UCTE (.uct), or CGMES (.zip: the CIM "
                 "profiles, with the boundary set if the model has one).")
        st.caption("MATPOWER `.m` · pandapower `.json` / `.xlsx` · UCTE `.uct` · CGMES `.zip` (CIM 2.4.15 or 3.0). "
                   "A synthetic week of data is generated for it; upload your own data from the header later.")
        fixed_pf = st.checkbox("Start generators at a fixed power factor (pf 1.0)", value=True, key="launch_net_pf",
                               help="Unticked, they keep voltage control. Change each unit afterwards in the "
                                    "System tab.")
        if st.button("Upload and load", key="launch_net_upload", type="primary", width="stretch",
                     disabled=file is None, icon=":material/upload:"):
            with st.spinner("Loading the network and generating a synthetic week…"):
                try:
                    with httpx.Client(timeout=max(HTTP_TIMEOUT, 300)) as client:
                        r = client.post(f"{_cfg.BASE_URL}/api/network/upload",
                                        files={"file": (file.name, file.getvalue())},
                                        data={"convert_gen_to_sgen": "true" if fixed_pf else "false",
                                              "tap_policy": "current"})
                    body = r.json() if r.headers.get("content-type", "").startswith("application/json") else {}
                except Exception as exc:  # noqa: BLE001
                    st.error(f"The upload could not reach the backend: {exc}")
                    return
            if r.status_code >= 400:
                st.error(str(body.get("detail") or r.text))
                return
            st.cache_data.clear()
            st.session_state.pop("scenario_launch", None)            # the picker reads Resume, now loaded
            st.session_state._launch_upload_note = (
                f"Loaded **{file.name}**: {body.get('n_buses', '?')} buses · {body.get('n_lines', '?')} lines · "
                f"{body.get('n_trafos', '?')} transformers. It is what *Resume* loads from now on.")
            st.rerun()


def _render_ready_to_start(provider: str) -> None:
    """
    The already-configured case: confirm what will be used and get out of the way.

    Starting is a single click — no re-entering settings that are already saved.
    """
    mc = _cached_model_check(provider) if provider in _CHECKED_PROVIDERS else None
    if mc is not None and mc.blocks_start:
        st.error(_model_problem_text(mc))
        if st.button("Check again", width="stretch"):
            st.session_state.pop("_model_checks", None)
            st.rerun()
        with st.expander("Change settings", expanded=True):
            if _SETTINGS_RENDERERS[provider](key_prefix="launch"):
                _lui.ready_line("Saved.")
                st.rerun()
        return

    if provider == "google":
        key = os.environ.get("GEMINI_API_KEY", "")
        raw = os.environ.get("GEMINI_THINKING_LEVEL")
        level = (GEMINI_THINKING_LEVEL if raw is None else raw).strip().lower()
        reasoning = f"`{level}`" if level in GEMINI_THINKING_LEVELS else "model default"
        model = _launch_env().get("GEMINI_MODEL") or os.environ.get("GEMINI_MODEL") or GEMINI_MODEL
        _lui.ready_line(
            f"Ready — model `{model}`, "
            f"reasoning {reasoning}, key `…{key[-4:]}` loaded from `.env`."
        )
    elif provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
        model = _launch_env().get("OPENAI_MODEL") or os.environ.get("OPENAI_MODEL") or OPENAI_MODEL
        base = os.environ.get("OPENAI_BASE_URL") or OPENAI_BASE_URL
        where = "" if base == OPENAI_BASE_URL else f" via `{base}`"
        effort = os.environ.get("OPENAI_REASONING_EFFORT") or OPENAI_REASONING_EFFORT
        reasoning = f", reasoning `{effort}`" if effort else ""
        # The endpoint is derived from the other settings under "auto", so
        # naming it here is the only way the user can see which one applies.
        #
        # Built fresh rather than read off get_provider(): that instance is
        # memoised, so it reports the settings in force when it was first
        # constructed, not the ones on screen. A bare provider costs nothing —
        # no client, no request.
        endpoint = ("/v1/responses" if _OpenAIProvider().uses_responses
                    else "/v1/chat/completions")
        _lui.ready_line(
            f"Ready — model `{model}`{reasoning} via `{endpoint}`, "
            f"key `…{key[-4:]}` loaded from `.env`{where}."
        )
    elif provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        model = _launch_env().get("ANTHROPIC_MODEL") or os.environ.get("ANTHROPIC_MODEL") or ANTHROPIC_MODEL
        effort = os.environ.get("ANTHROPIC_EFFORT") or ANTHROPIC_EFFORT
        thinking = (os.environ.get("ANTHROPIC_THINKING", "1").strip().lower()
                    not in ("0", "false", "no"))
        # Effort is meaningless without saying whether thinking is on at all —
        # the same reason the OpenAI branch names its endpoint.
        depth = (f"effort `{effort}`" if effort else "default effort")
        if not thinking:
            depth += ", thinking off"
        _lui.ready_line(
            f"Ready — model `{model}`, {depth}, "
            f"key `…{key[-4:]}` loaded from `.env`."
        )
    elif provider in _lui.COMPAT:
        env = _launch_env()
        option = _catalog.option(st.session_state.get("_launch_option") or _catalog.active_option_id())
        key = os.environ.get(option["key_env"], "")
        model = env.get(option["model_env"]) or os.environ.get(option["model_env"], "")
        if not model:
            st.warning("Choose a model above.")
            return
        _lui.ready_line(f"Ready — {option['display_name']}, model `{model}`, key `…{key[-4:]}` loaded from `.env`.")
        _lui.smoke_test_button(option, model, "ready")
    else:
        model = os.environ.get("OLLAMA_MODEL", "")
        info = ollama_probe()
        if not info["reachable"]:
            st.error("Ollama is not running. Start it with `ollama serve`, then re-check.")
            if st.button("Check again", width="stretch"):
                st.rerun()
            return
        if model not in {m["name"] for m in info["models"]}:
            st.error(f"Model `{model}` is no longer installed. Pull it or pick another below.")
            _render_ollama_setup()
            return
        _lui.ready_line(
            f"Ready — `{model}` on Ollama {info['version']}, "
            f"context {int(os.environ.get('OLLAMA_NUM_CTX') or OLLAMA_NUM_CTX):,} tokens."
        )

    if mc is not None and mc.status == _model_check.UNVERIFIED:
        st.warning(
            f"Could not confirm `{mc.model}` with the provider ({mc.message}). "
            "Starting is still possible; a retired model would fail on the "
            "first question."
        )
    elif mc is not None and mc.newer:
        st.info(
            f"A newer **{_model_check.family(mc.model)}** model is available: "
            f"`{mc.newer}`. CONDUCTOR keeps using `{mc.model}` until you change "
            "it under **Change settings** — session logs record which model "
            "answered, so a switch is always your decision."
        )

    if st.button("Start CONDUCTOR", type="primary", width="stretch",
                 disabled=bool(st.session_state.get("_launch_blocked"))):
        _write_env({"LLM_PROVIDER": provider, **_launch_env()})
        _warm_up_if_needed()
        st.session_state._launched = True
        st.rerun()

    with st.expander("Change settings"):
        saved = _SETTINGS_RENDERERS.get(provider, _render_ollama_settings)(
            key_prefix="launch"
        )
        if saved:
            st.success("Saved.")
            st.rerun()




def render_launch_gate() -> None:
    """Show the launch screen on first load; stops execution until a backend is chosen."""
    if not st.session_state.get("_launched"):
        _render_brand_block(_BRAND_NAME, _BRAND_TAGLINE, image_width=120)
        st.caption(_BRAND_CAPTION)
        # Side by side: what to load, and how to run the assistant — both on one
        # screen, with Start at the end of the second.
        _col_load, _col_model = st.columns(2, gap="large", border=True)
        with _col_load:
            st.markdown("### 1 · Choose what to load")
            _render_scenario_picker(key="launch", immediate=True)
            _render_launch_upload()
            _render_context_choice("launch")
            st.divider()
            st.caption("Switch any time from **Settings → Scenario**. Your uploads, here or from the header "
                       "(**Upload Network**, **Upload Data**), are what *Resume* loads; demos never replace them.")
        with _col_model:
            st.markdown("### 2 · Choose how to run the assistant")
            # Tier, option and model, then everything worth knowing before Start —
            # all from the provider catalog and live discovery (launch_ui.py).
            _option = _lui.tier_picker("launch")
            _model, _choices = _lui.model_picker(_option, "launch")
            _usable = _lui.info_card(_option, _model, _choices)
            _blocked = next((m.get("blocked") for m in _choices.get("models") or [] if m["id"] == _model), None)
            _env = _lui.option_env(_option, _model)
            if _option.id == "openai_paid":
                _env["OPENAI_BASE_URL"] = _option["base_url"]
            st.session_state._launch_option = _option.id
            st.session_state._launch_env = _env
            st.session_state._launch_blocked = (not _usable) or bool(_blocked) or \
                (_option["discovery"] != "static" and not _model)
            _picked = _option.provider
            if _picked not in _lui.COMPAT and _model is not None and _provider_configured(_picked):
                _lui.smoke_test_button(_option, _model, "launch")
        # Start, under both choices: the columns hold only what to choose, and the last step is one place.
        _, _col_start, _ = st.columns([1, 2, 1])
        with _col_start:
            if _picked in _lui.COMPAT and not _provider_configured(_picked):
                _blocked_now = st.session_state._launch_blocked
                if _lui.compat_form(_option, _model, "launch", _write_env, choices=_choices,
                                    submit="Save key" if _blocked_now else "Save & Start"):
                    if not _blocked_now:
                        st.session_state._launched = True
                    st.rerun()
            elif _provider_configured(_picked):
                _render_ready_to_start(_picked)
            else:
                _SETUP_RENDERERS[_picked]()

        st.stop()  # Do not render the rest of the app until a backend is chosen

