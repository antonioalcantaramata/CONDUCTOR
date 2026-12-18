"""ui/theme.py — Brand assets, provider display labels, and global CSS theme."""

from __future__ import annotations

import base64
import pathlib

import streamlit as st

from agent.providers import get_provider

_APP_DIR = pathlib.Path(__file__).resolve().parents[1]
_REPO_ROOT = _APP_DIR.parent
_DATA_FILES_DIR = _REPO_ROOT / "data_files"
_SYSTEMS_DIR = _REPO_ROOT / "systems"
_LOGO_PATH = _APP_DIR / "assets" / "conductor-mark.png"
_MARK_SVG_PATH = _APP_DIR / "assets" / "conductor-mark.svg"
_APP_ICON_PATH = _APP_DIR / "assets" / "conductor-app-icon.png"
_AVATARS = {"assistant": str(_LOGO_PATH)}
_ENV_PATH = _APP_DIR / ".env"

_PROVIDER_LABELS = {
    "google": "Google Gemini API",
    "openai": "OpenAI API (or compatible)",
    "anthropic": "Anthropic API (Claude)",
    "ollama": "Ollama (local)",
    "openrouter": "OpenRouter",
    "nvidia": "NVIDIA Build",
    "deepseek": "DeepSeek API",
}


def _active_model_label() -> str:
    """Model id of the selected backend, for the info panel."""
    try:
        return get_provider().model
    except Exception:  # noqa: BLE001 — never let the badge break the page
        return "unknown"


_BRAND_NAME = "CONDUCTOR"
_BRAND_TAGLINE = "Ask, test and decide: a solver-grounded AI assistant for distribution grids"
_BRAND_CAPTION = (
    "Grid studies in plain language — security, N-1, probabilistic risk, flexibility and "
    "hosting capacity — on a network read in its own language, CIM, with changes tested as "
    "proposals and every figure traced to the solver that produced it."
)


def _image_as_data_uri(path: pathlib.Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    mime = "image/svg+xml" if path.suffix == ".svg" else "image/png"
    return f"data:{mime};base64,{data}"


# The brand mark, as a vector: crisp beside the chat box at any size.
_MARK_URI = _image_as_data_uri(_MARK_SVG_PATH)


def inject_css() -> None:
    """Inject CONDUCTOR global CSS styling."""
    st.markdown(
        """
        <style>
        /* Hide Streamlit's prototype Deploy button while keeping the menu accessible. */
        [data-testid="stAppDeployButton"], .stAppDeployButton { display: none !important; }
        .stApp {
            background: #F8F9FB;
        }
        .block-container {
            padding-top: 2rem !important;
        }
        .conductor-brand {
            display: flex;
            align-items: center;
            gap: 0.85rem;
            margin-bottom: 0.35rem;
        }
        .conductor-brand img {
            display: block;
            height: auto;
            flex-shrink: 0;
        }
        .conductor-brand-text {
            display: flex;
            flex-direction: column;
            justify-content: center;
            gap: 0.15rem;
        }
        .conductor-brand-title {
            margin: 0;
            color: #1F2430;
            font-size: 2rem;
            line-height: 1.05;
            font-weight: 800;
            letter-spacing: -0.01em;
        }
        .conductor-brand-tagline {
            margin: 0;
            color: #6E7484;
            font-size: 0.92rem;
            line-height: 1.35;
            max-width: 720px;
        }
        .conductor-brand-support {
            display: none;
        }
        .conductor-hero-shell {
            padding: 0.1rem 0 0.25rem 0;
            margin-bottom: 0.1rem;
        }
        /* Launch screen: centred editorial shell, crisp white step cards, subtle nested info surfaces. */
        .st-key-launch_shell {
            max-width: 1120px;
            margin: 0 auto;
        }
        .st-key-launch_hero {
            padding-bottom: 0.35rem;
            margin-bottom: 0.25rem;
        }
        .st-key-launch_grid > [data-testid="stHorizontalBlock"] {
            align-items: stretch !important;
        }
        .st-key-launch_grid > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            background: var(--cd-surface) !important;
            border: 1px solid var(--cd-border) !important;
            border-radius: 16px !important;
            padding: 1.15rem 1.35rem !important;
            box-shadow: 0 2px 10px rgba(16, 24, 40, 0.04) !important;
        }
        .st-key-launch_grid h3 {
            font-size: 1.04rem !important;
            font-weight: 700 !important;
            color: var(--cd-ink) !important;
            letter-spacing: -0.01em !important;
            padding-top: 0 !important;
            margin: 0 0 0.45rem 0 !important;
        }
        .st-key-launch_scenario_card {
            background: #F6F8FC;
            border-left: 3px solid var(--cd-brand);
            border-radius: 0 9px 9px 0;
            padding: 0.6rem 0.85rem;
            margin: 0.25rem 0 0.4rem;
        }
        .st-key-launch_scenario_card [data-testid="stCaptionContainer"],
        .st-key-launch_scenario_card [data-testid="stCaptionContainer"] p {
            margin: 0 !important;
            font-size: 0.84rem !important;
            line-height: 1.5 !important;
            color: #3E4556 !important;
        }
        .st-key-launch_grid [data-testid="stExpander"] details {
            border: 1px solid rgba(227, 231, 239, 0.85) !important;
            border-radius: 10px !important;
            background: #FAFBFC !important;
        }
        .st-key-launch_grid [data-testid="stExpander"] summary {
            font-size: 0.85rem !important;
            font-weight: 500 !important;
            padding: 0.42rem 0.65rem !important;
        }
        .st-key-launch_grid [class*="st-key-card_"] {
            background: #F8F9FB !important;
            border: 1px solid rgba(227, 231, 239, 0.9) !important;
            border-radius: 12px !important;
            padding: 0.85rem 0.95rem 0.9rem !important;
        }
        .st-key-launch_grid [class*="st-key-card_"] [data-testid="stMarkdownContainer"] {
            margin-bottom: 0 !important;
        }
        .st-key-launch_grid [class*="st-key-card_"] [data-testid="stExpander"] details {
            background: var(--cd-surface) !important;
        }
        .st-key-launch_grid [data-baseweb="select"] > div {
            background: #FAFBFC !important;
            border: 1px solid var(--cd-border) !important;
            border-radius: 8px !important;
        }
        .st-key-launch_cta {
            margin-top: 0.4rem;
        }
        .st-key-launch_cta [data-testid="stBaseButton-primary"] {
            min-height: 2.75rem !important;
            border-radius: 10px !important;
            font-size: 0.94rem !important;
            font-weight: 600 !important;
            box-shadow: 0 2px 8px rgba(29, 111, 232, 0.22);
        }
        .st-key-launch_cta [data-testid="stExpander"] details {
            border: 1px solid transparent !important;
            background: transparent !important;
        }
        .st-key-launch_cta [data-testid="stExpander"] details:hover {
            background: rgba(29, 111, 232, 0.04) !important;
        }
        .st-key-launch_cta [data-testid="stExpander"] details[open] {
            border-color: var(--cd-border) !important;
            background: var(--cd-surface) !important;
        }
        .st-key-launch_cta [data-testid="stExpander"] summary {
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            color: var(--cd-muted) !important;
        }
        .conductor-sidebar-copy {
            color: #5c6272;
            line-height: 1.55;
            margin-top: 0.35rem;
        }
        .conductor-sidebar-label {
            color: #7a8090;
            text-transform: uppercase;
            font-size: 0.74rem;
            letter-spacing: 0.08em;
            font-weight: 700;
            margin: 0.8rem 0 0.35rem 0;
        }
        /* ---- Visual system --------------------------------------------------
           One set of surfaces, borders and radii for the whole app. Selectors
           target Streamlit's data-testid attributes (checked on 1.63). */
        :root {
            --cd-ink: #2E3140;
            --cd-muted: #6E7484;
            --cd-border: #E3E7EF;
            --cd-surface: #FFFFFF;
            --cd-brand: #1D6FE8;
            --cd-brand-soft: #EEF4FF;
            --cd-shadow: 0 1px 2px rgba(16, 24, 40, 0.04), 0 1px 3px rgba(16, 24, 40, 0.04);
        }
        [data-testid="stSidebar"] {
            background: var(--cd-surface);
            border-right: 1px solid var(--cd-border);
        }
        /* Sidebar: no empty band above the first section, tighter dividers, borderless sleek rows. */
        [data-testid="stSidebarHeader"] { height: 2.1rem; min-height: 2.1rem; padding-bottom: 0; }
        [data-testid="stSidebarUserContent"] { padding-top: 0; }
        [data-testid="stSidebar"] hr { margin: 0.55rem 0 0.3rem 0; border-color: var(--cd-border); }
        [data-testid="stSidebar"] .conductor-sidebar-label:first-of-type { margin-top: 0.2rem; }
        .conductor-empty-hint {
            font-size: 0.8rem;
            color: var(--cd-muted);
            padding: 0.05rem 0.15rem 0.2rem;
            line-height: 1.4;
        }
        /* Compact Export + Context row under Conversations. */
        .st-key-sb_session_tools [data-testid="stHorizontalBlock"] {
            gap: 0.35rem !important;
        }
        .st-key-sb_session_tools [data-testid="stPopover"] button {
            min-height: 2rem !important;
            padding: 0.2rem 0.5rem !important;
            border-radius: 8px !important;
            border: 1px solid var(--cd-border) !important;
            background: #FAFBFC !important;
            font-size: 0.8rem !important;
            font-weight: 500 !important;
            color: var(--cd-ink) !important;
        }
        .st-key-sb_session_tools [data-testid="stPopover"] button:hover:not(:disabled) {
            border-color: var(--cd-brand) !important;
            color: var(--cd-brand) !important;
            background: var(--cd-brand-soft) !important;
        }
        .st-key-sb_session_tools [data-testid="stPopover"] button p {
            font-size: 0.8rem !important;
            font-weight: 500 !important;
        }
        /* Global popover polish: crisp elevation, compact padding, zero negative-margin overlaps. */
        [data-testid="stPopoverBody"] {
            border-radius: 12px !important;
            border: 1px solid var(--cd-border) !important;
            box-shadow: 0 12px 32px rgba(16, 24, 40, 0.11), 0 2px 6px rgba(16, 24, 40, 0.04) !important;
            padding: 0.8rem 0.95rem !important;
            background: var(--cd-surface) !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stVerticalBlock"] {
            gap: 0.55rem !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"],
        [data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] {
            margin: 0 !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] li {
            font-size: 0.82rem !important;
            line-height: 1.48 !important;
            color: #3E4556 !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] p {
            margin: 0 0 0.25rem 0 !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] p:last-child,
        [data-testid="stPopoverBody"] [data-testid="stMarkdownContainer"] ul:last-child {
            margin-bottom: 0 !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stCaptionContainer"] p {
            font-size: 0.78rem !important;
            line-height: 1.45 !important;
            margin: 0 !important;
        }
        [data-testid="stPopoverBody"] hr {
            margin: 0.35rem 0 !important;
            border-color: var(--cd-border) !important;
        }
        /* Nested expanders inside popovers: lightweight, compact, never bulky double boxes. */
        [data-testid="stPopoverBody"] [data-testid="stExpander"] details {
            border: 1px solid rgba(227, 231, 239, 0.85) !important;
            border-radius: 9px !important;
            background: #FAFBFC !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stExpander"] summary {
            padding: 0.34rem 0.55rem !important;
            font-size: 0.81rem !important;
            font-weight: 500 !important;
            color: var(--cd-ink) !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stExpander"] summary p {
            font-size: 0.81rem !important;
            font-weight: 500 !important;
            margin: 0 !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stExpanderDetails"] {
            padding: 0.45rem 0.55rem 0.5rem !important;
        }
        [data-testid="stPopoverBody"] [data-testid="stButton"] button,
        [data-testid="stPopoverBody"] [data-testid="stDownloadButton"] button {
            min-height: 2.05rem !important;
            padding: 0.22rem 0.7rem !important;
            font-size: 0.82rem !important;
            border-radius: 8px !important;
        }
        /* Sleek, compact file upload dropzones everywhere (popovers, launch card, dialogs). */
        [data-testid="stFileUploaderDropzone"] {
            padding: 0.5rem 0.75rem !important;
            border: 1px dashed #CBD4E1 !important;
            border-radius: 9px !important;
            background: var(--cd-surface) !important;
            min-height: 0 !important;
            gap: 0.45rem !important;
        }
        [data-testid="stFileUploaderDropzone"]:hover {
            border-color: var(--cd-brand) !important;
            background: var(--cd-brand-soft) !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            min-height: 1.85rem !important;
            padding: 0.15rem 0.65rem !important;
            font-size: 0.8rem !important;
            border-radius: 7px !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] {
            margin: 0 !important;
        }
        [data-testid="stFileUploaderDropzoneInstructions"] span,
        [data-testid="stFileUploaderDropzoneInstructions"] small {
            font-size: 0.74rem !important;
            color: var(--cd-muted) !important;
            line-height: 1.3 !important;
        }
        /* Compact guide popovers (Column guide, How it works). */
        [class*="st-key-guide_pop_"] {
            width: 336px;
            max-width: 84vw;
            max-height: 360px;
            overflow-y: auto;
            padding-right: 0.25rem;
        }
        [class*="st-key-sb_pop_"] {
            width: 296px;
            max-width: 82vw;
            gap: 0.4rem !important;
        }
        .guide-item {
            padding: 0.38rem 0;
            border-bottom: 1px solid rgba(227, 231, 239, 0.75);
        }
        .guide-item:last-child { border-bottom: none; padding-bottom: 0.1rem; }
        .guide-term {
            font-size: 0.8rem;
            font-weight: 700;
            color: var(--cd-ink);
            margin-bottom: 0.1rem;
        }
        .guide-def {
            font-size: 0.78rem;
            color: #4A5264;
            line-height: 1.42;
        }
        .guide-effect {
            font-size: 0.74rem;
            color: var(--cd-muted);
            line-height: 1.38;
            margin-top: 0.12rem;
        }
        /* Borderless clean sidebar expanders (Settings, Example queries) with crisp visible chevron. */
        [data-testid="stSidebar"] [data-testid="stExpander"] details {
            border: 1px solid transparent !important;
            border-radius: 9px !important;
            background: transparent !important;
            transition: background 0.12s ease, border-color 0.12s ease;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] details:hover {
            background: rgba(29, 111, 232, 0.045) !important;
            border-color: rgba(227, 231, 239, 0.85) !important;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] details[open] {
            border-color: var(--cd-border) !important;
            background: #FAFBFC !important;
            margin-bottom: 0.25rem;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary {
            padding: 0.38rem 0.55rem !important;
            font-weight: 500 !important;
            font-size: 0.83rem !important;
            color: var(--cd-ink) !important;
            border-bottom: none !important;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary p {
            font-size: 0.83rem !important;
            font-weight: 500 !important;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary [data-testid="stIconMaterial"] {
            color: var(--cd-muted) !important;
            font-size: 1rem !important;
        }
        [data-testid="stSidebar"] [data-testid="stExpander"] summary svg {
            color: var(--cd-muted) !important;
            opacity: 0.85 !important;
            width: 1rem !important;
            height: 1rem !important;
        }
        /* Operating point card: distinct sleek collapsible card — clearly interactive both collapsed & open. */
        [data-testid="stSidebar"] .st-key-op_card details {
            border: 1px solid var(--cd-border) !important;
            border-radius: 12px !important;
            background: #F6F8FC !important;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
            margin: 0.3rem 0 0.2rem !important;
        }
        [data-testid="stSidebar"] .st-key-op_card details:hover {
            border-color: rgba(29, 111, 232, 0.35) !important;
            background: #F2F6FD !important;
        }
        [data-testid="stSidebar"] .st-key-op_card details[open] {
            background: var(--cd-surface) !important;
            border-color: var(--cd-border) !important;
        }
        [data-testid="stSidebar"] .st-key-op_card summary {
            padding: 0.48rem 0.7rem !important;
            background: transparent !important;
        }
        [data-testid="stSidebar"] .st-key-op_card details[open] > summary {
            border-bottom: 1px solid rgba(227, 231, 239, 0.7) !important;
            background: #FAFBFC !important;
            border-radius: 11px 11px 0 0 !important;
        }
        [data-testid="stSidebar"] .st-key-op_card summary p {
            font-size: 0.82rem !important;
            font-weight: 600 !important;
            color: var(--cd-ink) !important;
            font-variant-numeric: tabular-nums;
        }
        [data-testid="stSidebar"] .st-key-op_card summary [data-testid="stIconMaterial"] {
            color: var(--cd-brand) !important;
        }
        [data-testid="stSidebar"] .st-key-op_card [data-testid="stExpanderDetails"] {
            padding: 0.65rem 0.75rem 0.65rem !important;
        }
        [data-testid="stSidebar"] .st-key-op_card [data-testid="stExpanderDetails"] [data-testid="stVerticalBlock"] {
            gap: 0.55rem !important;
        }
        [data-testid="stSidebar"] .st-key-op_card [data-testid="stMarkdownContainer"],
        [data-testid="stSidebar"] .st-key-op_card [data-testid="stCaptionContainer"] {
            margin-bottom: 0 !important;
        }
        .op-when { display: flex; justify-content: space-between; align-items: baseline; margin: 0.05rem 0; }
        .op-date { font-weight: 600; color: var(--cd-muted); font-size: 0.8rem; }
        .op-time { font-weight: 700; color: var(--cd-ink); font-size: 1.25rem;
                   font-variant-numeric: tabular-nums; letter-spacing: -0.02em; }
        [data-testid="stSidebar"] .st-key-sb_update details {
            margin-top: 0.35rem;
            background: var(--cd-brand-soft) !important;
            border-color: rgba(29, 111, 232, 0.18) !important;
        }
        [data-testid="stSidebar"] .st-key-sb_update summary p,
        [data-testid="stSidebar"] .st-key-sb_update summary [data-testid="stIconMaterial"] {
            color: var(--cd-brand) !important;
            font-size: 0.78rem !important;
        }
        /* Operating point card. */
        .op-when { display: flex; justify-content: space-between; align-items: baseline; }
        .op-date { font-weight: 600; color: var(--cd-ink); font-size: 0.9rem; }
        .op-time { font-weight: 700; color: var(--cd-ink); font-size: 1.4rem;
                   font-variant-numeric: tabular-nums; letter-spacing: -0.01em; }
        .op-strip { position: relative; margin: 0.15rem 0 0.4rem; }
        .op-track { position: relative; height: 6px; background: #EEF0F4; border-radius: 3px; margin: 4px 0; }
        .op-fill { position: absolute; top: 0; bottom: 0; border-radius: 3px; }
        .op-cursor { position: absolute; top: -3px; bottom: -3px; width: 2px; margin-left: -1px;
                     background: var(--cd-ink); border-radius: 1px; }
        .op-scale { display: flex; justify-content: space-between; font-size: 0.68rem;
                    color: var(--cd-muted); margin: -0.3rem 0 0.25rem; font-variant-numeric: tabular-nums; }
        .st-key-op_card [data-testid="stSliderThumbValue"] { display: none; }
        /* Three datasets on one row in the narrow sidebar. */
        .st-key-op_mode [data-testid="stButtonGroup"] > div { flex-wrap: nowrap; }
        .st-key-op_mode button { flex: 1 1 0; min-width: 0; padding: 0.2rem 0.35rem; min-height: 2rem; }
        .st-key-op_mode button p { font-size: 0.8rem; }
        .op-legend { display: flex; justify-content: space-between; gap: 0.4rem;
                     font-size: 0.72rem; color: var(--cd-muted); line-height: 1.55; }
        .op-legend b { color: var(--cd-ink); font-weight: 600; }
        .op-dim { opacity: 0.55; }
        /* Example queries: a left-aligned list to scan, not a stack of buttons. */
        .st-key-examples_list { gap: 0.1rem; }
        [class*="st-key-eq_"] button {
            justify-content: flex-start;
            width: 100%;
            padding: 0.3rem 0.45rem;
            border-radius: 8px;
            color: var(--cd-ink);
        }
        [class*="st-key-eq_"] button:hover { background: var(--cd-brand-soft); color: var(--cd-brand); }
        [class*="st-key-eq_"] button p { text-align: left; font-size: 0.86rem; line-height: 1.35; }
        [class*="st-key-eq_"] button > div,
        [class*="st-key-eq_"] button > div > span { align-items: flex-start; }
        [class*="st-key-eq_"] button [data-testid="stIconMaterial"] { color: var(--cd-brand); margin-top: 0.1rem; }
        /* Sidebar saved-conversations list: minimalistic single-line hover-action rows. */
        .st-key-conversations_list { gap: 0.1rem; }
        .st-key-conversations_list [data-testid="stHorizontalBlock"] {
            gap: 0.08rem !important;
            align-items: center !important;
        }
        .st-key-conversations_list [data-testid="stColumn"] {
            min-width: 0 !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_row_"] {
            border-radius: 8px;
            padding: 0 0.18rem;
            transition: background 0.12s ease;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_row_"]:hover {
            background: rgba(29, 111, 232, 0.06);
        }
        [data-testid="stSidebar"] [class*="st-key-conv_row_active_"],
        [data-testid="stSidebar"] [class*="st-key-conv_row_active_"]:hover {
            background: var(--cd-brand-soft) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_row_editing_"],
        [data-testid="stSidebar"] [class*="st-key-conv_row_editing_"]:hover {
            background: transparent !important;
            padding: 0 !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_open_"] button {
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            width: 100% !important;
            min-height: 1.9rem !important;
            padding: 0.2rem 0.35rem !important;
            border-radius: 6px !important;
            border: none !important;
            background: transparent !important;
            color: var(--cd-ink) !important;
            text-align: left !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_open_"] button:hover {
            background: transparent !important;
            color: var(--cd-brand) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_open_"] button > div,
        [data-testid="stSidebar"] [class*="st-key-conv_open_"] button [data-testid="stMarkdownContainer"] {
            width: 100%;
            min-width: 0;
            text-align: left !important;
            justify-content: flex-start !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_open_"] button p {
            text-align: left !important;
            font-size: 0.83rem !important;
            font-weight: 400;
            line-height: 1.3 !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            margin: 0 !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_open_active_"] button p {
            font-weight: 600 !important;
            color: var(--cd-brand) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_ren_"] button,
        [data-testid="stSidebar"] [class*="st-key-conv_del_"] button,
        [data-testid="stSidebar"] [class*="st-key-conv_save_"] button,
        [data-testid="stSidebar"] [class*="st-key-conv_cancel_"] button {
            min-height: 1.65rem !important;
            min-width: 1.55rem !important;
            padding: 0.08rem !important;
            border: none !important;
            border-radius: 6px !important;
            background: transparent !important;
            color: var(--cd-muted) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_ren_"] button [data-testid="stIconMaterial"],
        [data-testid="stSidebar"] [class*="st-key-conv_del_"] button [data-testid="stIconMaterial"],
        [data-testid="stSidebar"] [class*="st-key-conv_save_"] button [data-testid="stIconMaterial"],
        [data-testid="stSidebar"] [class*="st-key-conv_cancel_"] button [data-testid="stIconMaterial"] {
            font-size: 0.98rem !important;
        }
        /* Pencil & trash appear cleanly only on row hover (or keyboard focus). */
        [data-testid="stSidebar"] [class*="st-key-conv_ren_"] button,
        [data-testid="stSidebar"] [class*="st-key-conv_del_"] button {
            opacity: 0;
            transition: opacity 0.14s ease, color 0.12s ease, background 0.12s ease;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_row_"]:hover [class*="st-key-conv_ren_"] button,
        [data-testid="stSidebar"] [class*="st-key-conv_row_"]:hover [class*="st-key-conv_del_"] button,
        [data-testid="stSidebar"] [class*="st-key-conv_row_"]:focus-within [class*="st-key-conv_ren_"] button,
        [data-testid="stSidebar"] [class*="st-key-conv_row_"]:focus-within [class*="st-key-conv_del_"] button {
            opacity: 0.72;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_ren_"] button:hover {
            opacity: 1 !important;
            color: var(--cd-brand) !important;
            background: rgba(29, 111, 232, 0.10) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_del_"] button:hover {
            opacity: 1 !important;
            color: #dc2626 !important;
            background: rgba(220, 38, 38, 0.10) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_row_editing_"] [data-testid="stTextInputRootElement"] {
            min-height: 1.9rem !important;
            border-radius: 7px !important;
            background: var(--cd-surface) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_row_editing_"] input {
            font-size: 0.82rem !important;
            padding: 0.22rem 0.5rem !important;
            line-height: 1.25 !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_save_"] button:not(:disabled) {
            color: var(--cd-brand) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_save_"] button:not(:disabled):hover {
            background: var(--cd-brand-soft) !important;
        }
        [data-testid="stSidebar"] [class*="st-key-conv_cancel_"] button:hover {
            color: var(--cd-ink) !important;
            background: rgba(46, 49, 64, 0.08) !important;
        }
        /* Minimalist chat layout: clean right-aligned compact user pills without red avatar,
           and airy light-surface assistant replies so charts and evidence lead the eye. */
        [data-testid="stChatMessage"] {
            background: var(--cd-surface);
            border: 1px solid rgba(227, 231, 239, 0.85);
            border-radius: 14px;
            padding: 0.85rem 1.05rem;
            box-shadow: 0 1px 2px rgba(16, 24, 40, 0.03);
            margin-bottom: 0.65rem;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            background: var(--cd-brand-soft);
            border: 1px solid rgba(29, 111, 232, 0.16);
            box-shadow: none;
            width: fit-content;
            max-width: 78%;
            margin-left: auto;
            padding: 0.55rem 0.95rem !important;
            border-radius: 16px 16px 4px 16px;
            align-items: center !important;
            gap: 0 !important;
        }
        [data-testid="stChatMessageAvatarUser"] {
            display: none !important;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"],
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] {
            padding: 0 !important;
            margin: 0 !important;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stVerticalBlock"] {
            gap: 0 !important;
        }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stMarkdownContainer"] p {
            margin: 0 !important;
            line-height: 1.45 !important;
            color: var(--cd-ink);
        }
        /* Clean starter chips on empty chat state. */
        .st-key-welcome_card {
            background: var(--cd-surface);
            border: 1px solid var(--cd-border);
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            margin-bottom: 0.75rem;
        }
        .st-key-welcome_starters [data-testid="stButton"] button {
            justify-content: flex-start !important;
            text-align: left !important;
            border: 1px solid var(--cd-border) !important;
            background: #FAFBFC !important;
            border-radius: 10px !important;
            padding: 0.45rem 0.7rem !important;
            min-height: 2.3rem !important;
            font-weight: 500 !important;
            color: var(--cd-ink) !important;
            transition: border-color 0.12s ease, background 0.12s ease, color 0.12s ease;
        }
        .st-key-welcome_starters [data-testid="stButton"] button:hover {
            border-color: var(--cd-brand) !important;
            background: var(--cd-brand-soft) !important;
            color: var(--cd-brand) !important;
        }
        .st-key-welcome_starters [data-testid="stButton"] button p {
            text-align: left !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
            line-height: 1.35 !important;
        }
        .st-key-welcome_starters [data-testid="stButton"] button [data-testid="stIconMaterial"] {
            color: var(--cd-brand) !important;
            font-size: 1rem !important;
        }
        /* Compact borderless evidence expander when an answer has no graded figures/claims. */
        [class*="st-key-evcompact_"] [data-testid="stExpander"] details {
            border: none !important;
            background: transparent !important;
            box-shadow: none !important;
        }
        [class*="st-key-evcompact_"] [data-testid="stExpander"] summary {
            padding: 0.15rem 0.25rem !important;
            font-size: 0.78rem !important;
            font-weight: 500 !important;
            color: var(--cd-muted) !important;
        }
        [class*="st-key-evcompact_"] [data-testid="stExpander"] summary:hover {
            color: var(--cd-ink) !important;
        }
        [class*="st-key-evcompact_"] [data-testid="stExpander"] summary p {
            font-size: 0.78rem !important;
            font-weight: 500 !important;
        }
        [data-testid="stChatMessageContent"] p { line-height: 1.6; }
        /* Each chart in its own soft card. */
        [data-testid="stPlotlyChart"] {
            background: var(--cd-surface);
            border: 1px solid var(--cd-border);
            border-radius: 12px;
            padding: 0.35rem;
        }
        [data-testid="stExpander"] details {
            border-radius: 12px;
            border-color: var(--cd-border);
            background: var(--cd-surface);
        }
        [data-testid="stExpander"] summary { font-weight: 600; }
        /* The question box as a raised card. */
        [data-testid="stForm"] {
            padding: 0.5rem 0.7rem;
            background: var(--cd-surface);
            border: 1px solid var(--cd-border);
            border-radius: 14px;
            box-shadow: 0 2px 8px rgba(16, 24, 40, 0.06);
        }
        [data-testid="stButton"] button,
        [data-testid="stFormSubmitButton"] button {
            border-radius: 10px;
            font-weight: 600;
        }
        [data-testid="stBaseButton-secondary"] {
            border-color: var(--cd-border);
        }
        [data-testid="stBaseButton-secondary"]:hover {
            border-color: var(--cd-brand);
            color: var(--cd-brand);
        }
        [data-testid="stTab"] { font-weight: 600; }
        [data-testid="stAlert"] { border-radius: 10px; }
        [data-testid="stCaptionContainer"] {
            color: #5A6273 !important;
            opacity: 1 !important;
        }
        [data-testid="stCaptionContainer"] p {
            color: #5A6273 !important;
            opacity: 1 !important;
        }
        /* Crisp, legible section descriptions under sub-view selectors (CIM layer, Model assumptions, Names). */
        .conductor-pane-desc {
            font-size: 0.9rem;
            line-height: 1.5;
            color: #3E4556;
            border-left: 2.5px solid #CBD9F6;
            padding: 0.12rem 0 0.12rem 0.7rem;
            margin: 0.15rem 0 0.45rem 0;
        }
        .conductor-pane-desc b { color: var(--cd-ink); font-weight: 600; }
        /* Once a conversation has started, the hero shrinks to a single line so
           the answers, not the branding, fill the screen. */
        .conductor-hero-compact .conductor-brand img { width: 46px !important; }
        .conductor-hero-compact .conductor-brand-title { font-size: 1.5rem; }
        .conductor-hero-compact .conductor-brand-tagline,
        .conductor-hero-compact .conductor-brand-support { display: none; }
        .conductor-hero-compact { padding: 0; margin-bottom: 0; }
        /* The AI agent's label: a different accent from tool output, because its
           text is model reasoning, not a solver result. */
        .conductor-ai-comment-label {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #5b3fc4;
            margin-bottom: 0.2rem;
        }
        /* The AI agent panel stays in view beside a long conversation. Both
           columns stretch to the row's height, so the panel can stick inside its
           own; without support it simply sits at the top of its column. */
        .st-key-chat_layout [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
        [data-testid="stColumn"]:has(.st-key-ai_panel) > [data-testid="stVerticalBlock"],
        [data-testid="stColumn"]:has(.st-key-ai_panel_closed) > [data-testid="stVerticalBlock"] { height: 100%; }
        [data-testid="stLayoutWrapper"]:has(> .st-key-ai_panel), .st-key-ai_panel,
        [data-testid="stLayoutWrapper"]:has(> .st-key-ai_panel_closed), .st-key-ai_panel_closed {
            position: sticky; top: 4rem;
        }
        .st-key-ai_panel { max-height: calc(100vh - 7rem); overflow-y: auto; padding-right: 0.25rem; }
        /* The collapsed panel's launcher: a round button in the AI agent's purple. */
        .st-key-ai_panel_closed { align-items: center; }
        .st-key-agent_open button, .st-key-agent_open_flag button {
            position: relative;
            width: 2.9rem; height: 2.9rem; min-height: 2.9rem;
            padding: 0; border-radius: 50%;
            border: 1.5px solid #8E5CD9;
            background: rgba(107, 79, 216, 0.10);
            box-shadow: 0 2px 8px rgba(91, 63, 196, 0.18);
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }
        .st-key-agent_open button p, .st-key-agent_open_flag button p { font-size: 1.35rem; line-height: 1; }
        .st-key-agent_open button:hover, .st-key-agent_open_flag button:hover {
            transform: scale(1.06); box-shadow: 0 4px 14px rgba(91, 63, 196, 0.30);
        }
        .st-key-agent_open_flag button { background: #6B4FD8; border-color: #5b3fc4; }
        /* The panel's hide button, in the same style: smaller, outlined. */
        .st-key-agent_hide button {
            width: 2.2rem; height: 2.2rem; min-height: 2.2rem;
            padding: 0; border-radius: 50%;
            border: 1.5px solid #8E5CD9;
            background: rgba(107, 79, 216, 0.08);
            color: #5b3fc4;
            box-shadow: 0 1px 5px rgba(91, 63, 196, 0.15);
            transition: transform 0.12s ease, box-shadow 0.12s ease;
        }
        .st-key-agent_hide button:hover {
            transform: scale(1.06); color: #4a2fb0;
            background: rgba(107, 79, 216, 0.16); box-shadow: 0 3px 10px rgba(91, 63, 196, 0.28);
        }
        .st-key-agent_open_flag button::after {
            content: ""; position: absolute; top: 1px; right: 1px;
            width: 0.7rem; height: 0.7rem; border-radius: 50%;
            background: #E8A317; border: 2px solid #ffffff;
        }
        [class*="st-key-aibox_"] {
            background: rgba(107, 79, 216, 0.06);
            border-left: 3px solid #8E5CD9;
            border-radius: 8px;
            padding: 0.75rem 1rem 0.8rem 1rem;
            margin: 0.25rem 0 0.85rem 0;
            gap: 0.5rem;
        }
        /* The label keeps its own line: Streamlit tightens the space between the
           two markdown elements, and the label sat on the first line of text. */
        [class*="st-key-aibox_"] .conductor-ai-comment-label {
            display: block; margin: 0; padding-bottom: 0.35rem; line-height: 1.2;
        }
        [class*="st-key-aibox_"] [data-testid="stMarkdownContainer"] p { line-height: 1.55; margin: 0 0 0.55rem 0; }
        [class*="st-key-aibox_"] [data-testid="stMarkdownContainer"] > *:last-child,
        [class*="st-key-aibox_"] [data-testid="stMarkdownContainer"] p:last-child { margin-bottom: 0; }
        [class*="st-key-aibox_"] [data-testid="stMarkdownContainer"] ul,
        [class*="st-key-aibox_"] [data-testid="stMarkdownContainer"] ol { margin: 0.1rem 0 0.55rem 0; padding-left: 1.2rem; }
        /* The waiting line in the chat box's place: centred, with a spinner. */
        .st-key-chat_busy { min-height: 2.9rem; justify-content: center; }
        .st-key-chat_busy [data-testid="stMarkdownContainer"] p { margin: 0; }
        .conductor-busy {
            display: flex; align-items: center; gap: 0.75rem;
            min-height: 2.9rem; padding: 0 0.35rem;
            color: #5b6170; font-size: 0.98rem; line-height: 1.3;
        }
        .conductor-stale {
            font-size: 0.8rem; color: #8a5a00; background: rgba(240, 170, 30, 0.12);
            border: 1px solid rgba(240, 170, 30, 0.35); border-radius: 999px; padding: 0.12rem 0.6rem;
        }
        .conductor-criteria {
            font-size: 0.8rem; color: #5b4a8a; background: rgba(142, 92, 217, 0.08);
            border-radius: 0.5rem; padding: 0.3rem 0.6rem; margin: 0.1rem 0 0.4rem 0;
        }
        /* An answer that changed the session's settings: informative, not a warning. */
        .conductor-settings {
            font-size: 0.8rem; color: #1d4f9c; background: rgba(29, 111, 232, 0.08);
            border: 1px solid rgba(29, 111, 232, 0.3); border-radius: 999px; padding: 0.12rem 0.6rem;
        }
        .conductor-settings.undone { color: #5b6472; background: rgba(120, 130, 145, 0.08);
            border-color: rgba(120, 130, 145, 0.3); }
        /* A note with its action (Undo, Rerun) is one chip: the keyed container
           draws it, the action is its right-hand end, behind a hairline. */
        [class*="st-key-setchg_"], [class*="st-key-setundone_"], [class*="st-key-stale_"] {
            width: fit-content !important; max-width: 100%; flex: 0 1 auto; flex-wrap: nowrap !important;
            gap: 0 !important; align-items: stretch !important;
            border: 1px solid; border-radius: 0.9rem; overflow: hidden; margin: 0.15rem 0 0.4rem 0;
        }
        [class*="st-key-setchg_"] { background: rgba(29, 111, 232, 0.08); border-color: rgba(29, 111, 232, 0.3); }
        [class*="st-key-setundone_"] { background: rgba(120, 130, 145, 0.08); border-color: rgba(120, 130, 145, 0.3); }
        [class*="st-key-stale_"] { background: rgba(240, 170, 30, 0.12); border-color: rgba(240, 170, 30, 0.35); }
        [class*="st-key-setchg_"] .conductor-settings, [class*="st-key-setundone_"] .conductor-settings,
        [class*="st-key-stale_"] .conductor-stale {
            display: block; background: none; border: none; border-radius: 0;
            padding: 0.24rem 0.75rem; line-height: 1.45;
        }
        /* Streamlit pulls markdown up by 1rem; inside a chip that collapses it. */
        [class*="st-key-setchg_"] [data-testid="stMarkdownContainer"],
        [class*="st-key-setundone_"] [data-testid="stMarkdownContainer"],
        [class*="st-key-stale_"] [data-testid="stMarkdownContainer"] { margin: 0 !important; }
        [class*="st-key-setchg_"] [data-testid="stMarkdownContainer"] p,
        [class*="st-key-setundone_"] [data-testid="stMarkdownContainer"] p,
        [class*="st-key-stale_"] [data-testid="stMarkdownContainer"] p { margin: 0; }
        /* The text takes the room and wraps; the action keeps its width. */
        [class*="st-key-setchg_"] [data-testid="stElementContainer"]:not(:has(button)),
        [class*="st-key-stale_"] [data-testid="stElementContainer"]:not(:has(button)) { flex: 0 1 auto; min-width: 0; }
        [class*="st-key-setchg_"] [data-testid="stElementContainer"]:has(button),
        [class*="st-key-stale_"] [data-testid="stElementContainer"]:has(button) { flex: none; align-self: stretch; }
        [class*="st-key-setchg_"] .stButton, [class*="st-key-stale_"] .stButton { height: 100%; }
        [class*="st-key-setchg_"] button, [class*="st-key-stale_"] button {
            height: 100%; min-height: 0; padding: 0 0.85rem; border-radius: 0;
            border-left: 1px solid rgba(29, 111, 232, 0.3); color: #1D6FE8;
        }
        [class*="st-key-stale_"] button { border-left-color: rgba(240, 170, 30, 0.35); color: #8a5a00; }
        /* The label on the note's own line: same size, same line box. */
        [class*="st-key-setchg_"] button [data-testid="stMarkdownContainer"],
        [class*="st-key-stale_"] button [data-testid="stMarkdownContainer"],
        [class*="st-key-setchg_"] button p, [class*="st-key-stale_"] button p {
            display: block; font-size: 0.8rem; font-weight: 600; line-height: 1.45; white-space: nowrap;
        }
        [class*="st-key-setchg_"] button:hover:not(:disabled) { background: rgba(29, 111, 232, 0.12); }
        [class*="st-key-stale_"] button:hover:not(:disabled) { background: rgba(240, 170, 30, 0.18); }
        .conductor-eq-group {
            font-size: 0.68rem; text-transform: uppercase; letter-spacing: 0.07em; font-weight: 700;
            color: #9aa0b0; line-height: 1.4; padding: 0.45rem 0.45rem 0.15rem;
        }
        .st-key-examples_list [data-testid="stMarkdownContainer"]:has(.conductor-eq-group) { margin-bottom: 0; }
        .conductor-spin {
            flex: none; width: 1.05rem; height: 1.05rem; border-radius: 50%;
            border: 2.5px solid rgba(29, 111, 232, 0.18); border-top-color: #1D6FE8;
            animation: conductor-spin 0.9s linear infinite;
        }
        .conductor-busy-agent .conductor-spin { border-color: rgba(107, 79, 216, 0.18); border-top-color: #6B4FD8; }
        .conductor-busy-agent { color: #5b3fc4; }
        @keyframes conductor-spin { to { transform: rotate(360deg); } }
        /* Discussion as a chat: the operator's messages as right-aligned bubbles. */
        .conductor-you-row { display: flex; justify-content: flex-end; margin: 0.25rem 0 0.5rem 0; }
        .conductor-you {
            max-width: 85%;
            background: #EEF3FC; border: 1px solid #DCE6F7; border-radius: 14px 14px 4px 14px;
            padding: 0.5rem 0.85rem; line-height: 1.45; color: var(--cd-ink);
        }
        .conductor-sent { color: var(--cd-muted); font-size: 0.85rem; margin: 0.1rem 0 0.4rem 0; }
        .conductor-study-title { font-weight: 600; }
        /* The question box stays at the bottom of the panel while the thread scrolls. */
        .st-key-adv_input {
            position: sticky; bottom: 0; z-index: 2;
            background: #f1f2fa;     /* the page under the advisor panel's tint */
            padding: 0.5rem 0 0.25rem 0; gap: 0.1rem;
            box-shadow: 0 -8px 12px -10px rgba(30, 40, 60, 0.18);
        }
        /* Who each box belongs to: CONDUCTOR (blue) runs studies; the advisor
           (violet, tinted panel) discusses and suggests. */
        .conductor-who {
            display: inline-flex; align-items: center; gap: 0.4rem; white-space: nowrap;
            color: var(--cd-ink); font-size: 0.78rem; font-weight: 700; letter-spacing: 0.08em;
            padding: 0 0.35rem 0 0.1rem;
            /* The input's container holds room below the box: centred on the box itself. */
            transform: translateY(0.24rem);
        }
        .conductor-who img { width: 26px; height: 26px; display: block; }
        /* Streamlit pulls a markdown block up by a paragraph's margin (-1rem): this
           one sits beside the box, so it keeps its centre. */
        [data-testid="stMarkdownContainer"]:has(.conductor-who) { margin-bottom: 0 !important; }
        [data-testid="stMarkdownContainer"]:has(.conductor-who) p { margin: 0; }
        .st-key-ai_panel {
            background: rgba(107, 79, 216, 0.035);
            border: 1px solid rgba(107, 79, 216, 0.16); border-radius: 14px;
            padding: 0.6rem 0.75rem 0.4rem 0.75rem;
        }
        /* Compact plain-text tables (Names, Generators, Costs, CIM): tight row density,
           constrained width for 2-column tables, and subtle hover-revealed pencil action. */
        [class*="st-key-tbl_filter_"] {
            max-width: 280px;
            margin-bottom: 0.25rem;
        }
        [class*="st-key-tbl_filter_"] [data-testid="stTextInputRootElement"] {
            min-height: 2rem !important;
            border-radius: 8px !important;
            background: var(--cd-surface) !important;
        }
        [class*="st-key-tbl_filter_"] input {
            font-size: 0.82rem !important;
            padding: 0.22rem 0.55rem !important;
        }
        [class*="st-key-gentable_"] {
            background: var(--cd-surface) !important;
            padding: 0.45rem 0.75rem !important;
            gap: 0 !important;
        }
        [class*="st-key-gentable_narrow_"] {
            max-width: 620px;
        }
        [class*="st-key-gentable_"] [data-testid="stVerticalBlock"] {
            gap: 0 !important;
        }
        [class*="st-key-gentable_"] [data-testid="stMarkdownContainer"] {
            margin-bottom: 0 !important;
        }
        [class*="st-key-gentable_"] [data-testid="stMarkdownContainer"] p {
            margin-bottom: 0 !important;
            line-height: 1.35 !important;
        }
        [class*="st-key-genrow_"] {
            border-top: 1px solid rgba(227, 231, 239, 0.75);
            padding: 0.14rem 0.25rem !important;
            border-radius: 5px;
            transition: background 0.1s ease;
        }
        [class*="st-key-genrow_"]:hover { background: rgba(29, 111, 232, 0.04); }
        .gen-head {
            display: inline-block;
            padding: 0.1rem 0.25rem 0.35rem;
            font-size: 0.74rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: var(--cd-muted);
        }
        .gen-cell { font-size: 0.85rem; color: var(--cd-ink); }
        .gen-changed {
            margin-left: 0.4rem; font-size: 0.68rem; font-weight: 600; color: var(--cd-brand);
            background: var(--cd-brand-soft); border-radius: 0.6rem; padding: 0.04rem 0.4rem;
        }
        [class*="st-key-genrow_"] [data-testid="stColumn"]:last-child [data-testid="stElementContainer"] {
            display: flex;
            justify-content: flex-end;
        }
        [class*="st-key-gentable_"] [data-testid="stButton"] button {
            min-height: 1.55rem !important;
            min-width: 1.65rem !important;
            padding: 0.06rem 0.25rem !important;
            color: var(--cd-muted) !important;
            opacity: 0;
            transition: opacity 0.12s ease, color 0.12s ease, background 0.12s ease;
        }
        [class*="st-key-gentable_"] [data-testid="stButton"] button [data-testid="stIconMaterial"] {
            font-size: 0.96rem !important;
        }
        [class*="st-key-genrow_"]:hover [data-testid="stButton"] button,
        [class*="st-key-genrow_"]:focus-within [data-testid="stButton"] button {
            opacity: 0.75 !important;
        }
        [class*="st-key-gentable_"] [data-testid="stButton"] button:hover {
            opacity: 1 !important;
            color: var(--cd-brand) !important;
            background: var(--cd-brand-soft) !important;
        }
        /* The network description: equal-height KPI cards with clean overflow handling. */
        .st-key-sem_headline [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
        .st-key-sem_headline [data-testid="stColumn"] {
            border: 1px solid var(--cd-border); border-radius: 0.65rem; padding: 0.6rem 0.8rem;
            background: var(--cd-surface);
            display: flex; flex-direction: column; justify-content: flex-start;
        }
        .st-key-sem_headline [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
        .st-key-sem_headline [data-testid="stMarkdownContainer"] p { margin-bottom: 0 !important; }
        .sem-label { font-size: 0.72rem; font-weight: 600; color: var(--cd-muted); text-transform: uppercase;
                     letter-spacing: 0.04em; }
        .sem-value { font-size: 1.05rem; font-weight: 700; color: var(--cd-ink); margin: 0.18rem 0; }
        .sem-how { font-size: 0.76rem; color: var(--cd-muted); line-height: 1.35; overflow-wrap: anywhere; }
        .st-key-sem_around_cards [data-testid="stColumn"] {
            border: 1px solid var(--cd-border); border-radius: 0.65rem; padding: 0.6rem 0.8rem;
            background: var(--cd-surface);
        }
        .st-key-sem_around_cards p { font-size: 0.88rem; margin-bottom: 0.35rem; }
        .sem-swatch { display: inline-block; width: 0.8rem; height: 0.8rem; border-radius: 0.2rem;
                      margin-right: 0.45rem; vertical-align: -0.1rem; }
        .st-key-sem_legend_card {
            background: var(--cd-surface) !important;
            padding: 0.75rem 0.95rem !important;
        }
        .st-key-sem_around_picker {
            max-width: 440px;
            margin-bottom: 0.25rem;
        }
        .st-key-sem_around_picker [data-baseweb="select"] > div {
            background: var(--cd-surface) !important;
            border: 1px solid var(--cd-border) !important;
            border-radius: 8px !important;
        }
        .st-key-sem_top_actions [data-testid="stPopover"] button,
        .st-key-sem_top_actions_gen [data-testid="stPopover"] button {
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            border-radius: 999px !important;
            min-height: 2rem !important;
            padding: 0.2rem 0.75rem !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            line-height: 1 !important;
            background: var(--cd-surface) !important;
            border: 1px solid var(--cd-border) !important;
            color: var(--cd-ink) !important;
        }
        .st-key-sem_top_actions [data-testid="stPopover"] button:hover,
        .st-key-sem_top_actions_gen [data-testid="stPopover"] button:hover {
            border-color: var(--cd-brand) !important;
            color: var(--cd-brand) !important;
            background: var(--cd-brand-soft) !important;
        }
        .st-key-sem_top_actions [data-testid="stPopover"] button p,
        .st-key-sem_top_actions_gen [data-testid="stPopover"] button p {
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            line-height: 1 !important;
            margin: 0 !important;
        }
        /* Keep CIM Export popover compact and proportional instead of wide modal-sized. */
        .st-key-sem_export_pop {
            width: 268px;
            max-width: 82vw;
            gap: 0.45rem !important;
        }
        .st-key-sem_export_pop [data-testid="stCaptionContainer"],
        .st-key-sem_export_pop [data-testid="stCaptionContainer"] p {
            margin: 0 !important;
            font-size: 0.78rem !important;
        }
        .st-key-sem_export_pop [data-testid="stButton"] button,
        .st-key-sem_export_pop [data-testid="stDownloadButton"] button {
            min-height: 2.1rem !important;
            font-size: 0.82rem !important;
            padding: 0.25rem 0.65rem !important;
            border-radius: 8px !important;
        }
        .st-key-sem_export_pop [data-testid="stExpander"] details {
            border-radius: 8px !important;
            border-color: var(--cd-border) !important;
            background: #FAFBFC !important;
        }
        .st-key-sem_export_pop [data-testid="stExpander"] summary {
            padding: 0.32rem 0.55rem !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
        }
        /* System header: tight single-line network summary + compact right-aligned Assumptions popover. */
        .st-key-sys_header_row [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
        .st-key-sys_header_row [data-testid="stMarkdownContainer"] p { margin-bottom: 0 !important; line-height: 1.4 !important; }
        .st-key-sys_title_line { gap: 0.45rem !important; flex-wrap: wrap !important; }
        .st-key-sys_title_line [data-testid="stCaptionContainer"] {
            margin: 0 !important;
            padding: 0 !important;
        }
        .st-key-sys_title_line [data-testid="stCaptionContainer"] p {
            margin: 0 !important;
            font-size: 0.88rem !important;
            line-height: 1.4 !important;
            color: var(--cd-muted) !important;
        }
        .st-key-sys_title_line [data-testid="stCaptionContainer"] p::before {
            content: "· ";
            margin-right: 0.1rem;
        }
        .st-key-sys_assump_pop [data-testid="stPopover"] button,
        .st-key-sys_assump_pop_active [data-testid="stPopover"] button {
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            border-radius: 999px !important;
            min-height: 2rem !important;
            padding: 0.2rem 0.75rem !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            line-height: 1 !important;
        }
        .st-key-sys_assump_pop [data-testid="stPopover"] button > div,
        .st-key-sys_assump_pop_active [data-testid="stPopover"] button > div,
        .st-key-sys_assump_pop [data-testid="stPopover"] button [data-testid="stMarkdownContainer"],
        .st-key-sys_assump_pop_active [data-testid="stPopover"] button [data-testid="stMarkdownContainer"] {
            display: inline-flex !important;
            align-items: center !important;
            margin: 0 !important;
            padding: 0 !important;
            line-height: 1 !important;
        }
        .st-key-sys_assump_pop [data-testid="stPopover"] button {
            background: var(--cd-surface) !important;
            border: 1px solid var(--cd-border) !important;
            color: var(--cd-ink) !important;
        }
        .st-key-sys_assump_pop [data-testid="stPopover"] button:hover {
            border-color: var(--cd-brand) !important;
            color: var(--cd-brand) !important;
            background: var(--cd-brand-soft) !important;
        }
        .st-key-sys_assump_pop_active [data-testid="stPopover"] button {
            background: var(--cd-brand-soft) !important;
            border: 1px solid rgba(29, 111, 232, 0.35) !important;
            color: var(--cd-brand) !important;
        }
        .st-key-sys_assump_pop [data-testid="stPopover"] button p,
        .st-key-sys_assump_pop_active [data-testid="stPopover"] button p {
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            line-height: 1 !important;
            margin: 0 !important;
        }
        /* Clean menu-item rows inside the compact Assumptions popover. */
        .st-key-sys_chips { width: 272px; max-width: 82vw; gap: 0.16rem !important; }
        .st-key-sys_chips button {
            justify-content: flex-start !important;
            text-align: left !important;
            border-radius: 8px !important;
            min-height: 2rem !important;
            padding: 0.22rem 0.6rem !important;
            font-weight: 500 !important;
        }
        .st-key-sys_chips [data-testid="stBaseButton-secondary"] {
            background: transparent !important;
            border-color: transparent !important;
            color: var(--cd-ink) !important;
        }
        .st-key-sys_chips [data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
            background: rgba(29, 111, 232, 0.06) !important;
            color: var(--cd-brand) !important;
        }
        .st-key-sys_chips [data-testid="stBaseButton-primary"] {
            background: var(--cd-brand-soft) !important;
            border-color: rgba(29, 111, 232, 0.22) !important;
            color: var(--cd-brand) !important;
        }
        .st-key-sys_chips button p { font-size: 0.82rem; font-weight: 500; text-align: left; }
        .st-key-sys_chips button [data-testid="stIconMaterial"] {
            font-size: 1rem !important;
            color: var(--cd-muted) !important;
        }
        .st-key-sys_chips [data-testid="stBaseButton-primary"] [data-testid="stIconMaterial"] {
            color: var(--cd-brand) !important;
        }
        /* Data tab: header, KPI coverage cards, and clean Data quality cards matching System. */
        .st-key-dv_header_row [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
        .st-key-dv_header_row [data-testid="stMarkdownContainer"] p { margin-bottom: 0 !important; }
        .st-key-dv_syn_btn button {
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            border-radius: 999px !important;
            min-height: 2rem !important;
            padding: 0.2rem 0.8rem !important;
            font-size: 0.82rem !important;
            font-weight: 500 !important;
            line-height: 1 !important;
            background: var(--cd-surface) !important;
            border: 1px solid var(--cd-border) !important;
            color: var(--cd-ink) !important;
        }
        .st-key-dv_syn_btn button:hover:not(:disabled) {
            border-color: var(--cd-brand) !important;
            color: var(--cd-brand) !important;
            background: var(--cd-brand-soft) !important;
        }
        .st-key-dv_syn_btn button p { font-size: 0.82rem !important; font-weight: 500 !important; line-height: 1 !important; margin: 0 !important; }
        /* Unified Data toolbar: exact same label baseline, control height (2.4rem), and crisp white surface. */
        .st-key-dv_controls {
            background: var(--cd-surface);
            border: 1px solid var(--cd-border);
            border-radius: 12px;
            padding: 0.65rem 0.85rem 0.75rem;
            margin: 0.15rem 0 0.35rem;
        }
        .st-key-dv_controls [data-testid="stWidgetLabel"] {
            min-height: 1.35rem !important;
            margin-bottom: 0.3rem !important;
            display: flex !important;
            align-items: center !important;
        }
        .st-key-dv_controls [data-testid="stWidgetLabel"] p {
            font-size: 0.72rem !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.05em !important;
            color: var(--cd-muted) !important;
            line-height: 1.2 !important;
            margin: 0 !important;
        }
        .st-key-dv_controls [data-testid="stButtonGroup"] button {
            min-height: 2.4rem !important;
            height: 2.4rem !important;
            font-size: 0.84rem !important;
            font-weight: 500 !important;
        }
        .st-key-dv_controls [data-baseweb="select"] > div {
            min-height: 2.4rem !important;
            background: #FAFBFC !important;
            border: 1px solid var(--cd-border) !important;
            border-radius: 8px !important;
            font-size: 0.85rem !important;
        }
        .st-key-dv_controls [data-baseweb="select"] > div:focus-within {
            border-color: var(--cd-brand) !important;
            background: var(--cd-surface) !important;
        }
        .st-key-dv_meta_cards [data-testid="stHorizontalBlock"] { align-items: stretch !important; }
        .st-key-dv_meta_cards [data-testid="stColumn"] {
            border: 1px solid var(--cd-border);
            border-radius: 0.65rem;
            padding: 0.55rem 0.8rem;
            background: var(--cd-surface);
        }
        .st-key-dv_meta_cards [data-testid="stMarkdownContainer"],
        .st-key-dv_meta_cards [data-testid="stMarkdownContainer"] p { margin-bottom: 0 !important; }
        .dv-meta-val {
            font-size: 0.94rem;
            font-weight: 600;
            color: var(--cd-ink);
            margin: 0.14rem 0;
            font-variant-numeric: tabular-nums;
        }
        [class*="st-key-dq_card_"] {
            background: var(--cd-surface) !important;
            padding: 0.7rem 0.9rem !important;
        }
        .dq-head {
            display: flex;
            justify-content: space-between;
            align-items: baseline;
            gap: 0.5rem;
            padding-bottom: 0.45rem;
            margin-bottom: 0.45rem;
            border-bottom: 1px solid var(--cd-border);
        }
        .dq-title { font-size: 0.92rem; font-weight: 700; color: var(--cd-ink); }
        .dq-summary { font-size: 0.78rem; color: var(--cd-muted); }
        .dq-row { display: flex; align-items: flex-start; gap: 0.5rem; margin: 0.3rem 0; }
        .dq-pill {
            flex: 0 0 auto;
            font-size: 0.7rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-radius: 999px;
            padding: 0.08rem 0.5rem;
            margin-top: 0.1rem;
        }
        .dq-ok { color: var(--ev-proved); background: var(--ev-proved-bg); }
        .dq-info { color: var(--cd-brand); background: var(--cd-brand-soft); }
        .dq-warn { color: var(--ev-estimated); background: var(--ev-estimated-bg); }
        .dq-err { color: var(--ev-unsupported); background: var(--ev-unsupported-bg); }
        .dq-msg { font-size: 0.85rem; color: var(--cd-ink); line-height: 1.45; }
        .st-key-dv_table_summary {
            background: var(--cd-surface) !important;
            padding: 0.75rem 0.95rem !important;
        }
        .dv-stat-block {
            padding: 0.45rem 0;
            border-bottom: 1px solid rgba(227, 231, 239, 0.75);
        }
        .dv-stat-block:last-of-type { border-bottom: none; }
        .dv-stat-row {
            display: flex;
            justify-content: space-between;
            gap: 0.5rem;
            font-size: 0.86rem;
            color: var(--cd-ink);
            font-variant-numeric: tabular-nums;
            margin: 0.16rem 0;
        }
        .dv-stat-row b { color: var(--cd-muted); font-weight: 600; margin-right: 0.2rem; }
        /* An advisor card: title, why, and a small hand-off to CONDUCTOR — tight. */
        [class*="st-key-card_"] { gap: 0.1rem; }
        /* Its title row never wraps: the title shrinks (and wraps its text). */
        [class*="st-key-row_"] { flex-wrap: nowrap !important; }
        [class*="st-key-row_"] > div:first-child { flex: 1 1 0 !important; min-width: 0 !important; }
        [class*="st-key-card_"] [data-testid="stCaptionContainer"] p { margin-bottom: 0; }
        [class*="st-key-card_"] [data-testid="stButton"] button {
            min-height: 1.6rem; padding: 0.05rem 0.65rem; border-radius: 0.8rem;
            color: var(--cd-brand); border-color: rgba(29, 111, 232, 0.35); background: var(--cd-surface);
        }
        [class*="st-key-card_"] [data-testid="stButton"] button p { font-size: 0.78rem; white-space: nowrap; }
        [class*="st-key-card_"] [data-testid="stButton"] button:hover { background: var(--cd-brand-soft); }
        .conductor-ai-badge {
            display: inline-block; white-space: nowrap;
            background: rgba(107, 79, 216, 0.10);
            color: #5b3fc4;
            border-radius: 0.6rem;
            padding: 0.05rem 0.5rem;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-right: 0.4rem;
        }
        /* ---- Evidence card under an answer (agent/evidence.py, robustness.py) ----
           One colour per evidence level, from strongest (green) to unsupported (red). */
        :root {
            --ev-proved: #0F7B5F;      --ev-proved-bg: #E7F5EF;
            --ev-power_flow: #1D6FE8;  --ev-power_flow-bg: #EEF4FF;
            --ev-optimised: #6B4FD8;   --ev-optimised-bg: #F1EDFC;
            --ev-estimated: #A85F00;   --ev-estimated-bg: #FFF3DD;
            --ev-input: #5C6272;       --ev-input-bg: #EFF1F5;
            --ev-derived: #5C6272;     --ev-derived-bg: #F4F5F8;
            --ev-interpretation: #8A6233; --ev-interpretation-bg: #F7F0E6;
            --ev-advice: #0E7490;      --ev-advice-bg: #E5F5F8;
            --ev-unsupported: #C2410C; --ev-unsupported-bg: #FDECE4;
        }
        [class*="st-key-evcard_"] {
            border: 1px solid var(--cd-border); border-radius: 0.7rem; background: #FAFBFC;
            padding: 0.55rem 0.8rem 0.3rem; gap: 0.3rem; box-shadow: none;
        }
        /* The investigation's record: one row per hypothesis, its verdict as a pill. */
        .inv-card { border: 1px solid var(--cd-border); border-radius: 0.75rem; background: var(--cd-surface);
                    padding: 0.6rem 0.85rem 0.3rem; box-shadow: var(--cd-shadow); margin: 0.35rem 0 0.6rem; }
        .inv-head { display: flex; flex-wrap: wrap; align-items: center; gap: 0.25rem 0.6rem;
                    padding-bottom: 0.4rem; border-bottom: 1px solid var(--cd-border); }
        .inv-symptom { font-size: 0.86rem; color: var(--cd-ink); font-weight: 600; min-width: 0; overflow-wrap: anywhere; }
        .inv-tally { margin-left: auto; font-size: 0.78rem; color: var(--cd-muted); white-space: nowrap; }
        .inv-row { display: flex; gap: 0.7rem; align-items: flex-start; padding: 0.5rem 0;
                   border-bottom: 1px solid var(--cd-border); }
        .inv-row:last-child { border-bottom: none; }
        .inv-pill { flex: 0 0 5.6rem; text-align: center; border-radius: 999px; font-size: 0.74rem; font-weight: 700;
                    padding: 0.14rem 0.4rem; margin-top: 0.05rem; }
        .inv-supported .inv-pill { color: var(--ev-proved); background: var(--ev-proved-bg); }
        .inv-refuted .inv-pill { color: var(--ev-input); background: var(--ev-input-bg); }
        .inv-untested .inv-pill { color: var(--ev-estimated); background: var(--ev-estimated-bg); }
        .inv-body { flex: 1 1 auto; min-width: 0; }
        .inv-hyp { font-size: 0.88rem; color: var(--cd-ink); font-weight: 600; line-height: 1.4; }
        .inv-refuted .inv-hyp { color: var(--cd-muted); }
        .inv-find { font-size: 0.84rem; color: var(--cd-ink); line-height: 1.45; margin-top: 0.12rem; }
        .inv-ev { font-size: 0.76rem; color: var(--cd-muted); margin-top: 0.2rem; }
        .inv-need { font-size: 0.82rem; color: var(--cd-ink); margin-top: 0.2rem; padding: 0.25rem 0.5rem;
                    border-left: 3px solid var(--ev-estimated); background: var(--ev-estimated-bg);
                    border-radius: 0 0.35rem 0.35rem 0; }
        @media (max-width: 640px) { .inv-pill { flex-basis: 4.6rem; } .inv-tally { margin-left: 0; } }
        /* Deep Research switch: an icon beside Run, outlined and named when on (not solid, so it
           is never read as a second Run); a bubble on hover. */
        [class*="st-key-deep_"] { position: relative; }
        [class*="st-key-deep_"] button[data-variant="pills"] { border-radius: 999px; min-height: 2.25rem;
            padding: 0 0.6rem; border: 1px solid var(--cd-border); background: transparent; color: var(--cd-muted); }
        [class*="st-key-deep_"] button[data-variant="pills"]:hover { color: var(--cd-brand); border-color: var(--cd-brand); }
        [class*="st-key-deep_"] button[aria-checked="true"],
        [class*="st-key-deep_"] button[aria-checked="true"] * { background: var(--cd-brand-soft) !important;
            border-color: var(--cd-brand) !important; color: var(--cd-brand) !important; }
        [class*="st-key-deep_"] button[aria-checked="true"] { border-width: 1.5px !important; }
        [class*="st-key-deep_"]:has(button[aria-checked="true"]):hover::before { display: none; }
        [class*="st-key-deep_"] button[aria-checked="true"]::after { content: "Deep Research"; font-size: 0.8rem;
            font-weight: 600; margin-left: 0.3rem; }
        [class*="st-key-deep_"]:hover::before { content: "Deep Research — for why questions"; position: absolute;
            bottom: calc(100% + 6px); right: 0; white-space: nowrap; font-size: 0.75rem; color: var(--cd-ink);
            background: var(--cd-surface); border: 1px solid var(--cd-border); border-radius: 0.4rem;
            padding: 0.2rem 0.5rem; box-shadow: var(--cd-shadow); z-index: 10; pointer-events: none; }
        /* Deep Research: the card while the operator waits, and the answer's badge. */
        .dr-card { border: 1px solid var(--cd-border); border-radius: 0.75rem; background: var(--cd-surface);
                   padding: 0.7rem 0.9rem 0.55rem; box-shadow: var(--cd-shadow); margin: 0.2rem 0 0.6rem; max-width: 46rem; }
        .dr-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.35rem; }
        .dr-title { font-size: 0.72rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
                    color: var(--cd-brand); }
        .dr-clock { font-size: 0.78rem; color: var(--cd-muted); font-variant-numeric: tabular-nums; }
        .dr-row { display: flex; align-items: center; gap: 0.55rem; padding: 0.28rem 0; font-size: 0.88rem;
                  color: var(--cd-ink); flex-wrap: wrap; }
        .dr-row .dr-label { min-width: 17.5rem; }
        .dr-todo .dr-label, .dr-skip .dr-label { color: var(--cd-muted); }
        .dr-detail { font-size: 0.78rem; color: var(--cd-muted); }
        .dr-dot { width: 0.55rem; height: 0.55rem; border-radius: 50%; border: 1.5px solid var(--cd-border);
                  display: inline-block; margin: 0 0.18rem; }
        .dr-ok { color: var(--ev-proved); font-weight: 700; width: 0.9rem; text-align: center; }
        .dr-skip { color: var(--cd-muted); width: 0.9rem; text-align: center; }
        .dr-spin { width: 0.8rem !important; height: 0.8rem !important; }
        .dr-known { margin-top: 0.45rem; padding: 0.4rem 0.6rem; border-left: 3px solid var(--cd-brand);
                    background: var(--cd-brand-soft); border-radius: 0 0.35rem 0.35rem 0; font-size: 0.84rem;
                    color: var(--cd-ink); }
        .dr-note { font-size: 0.86rem; color: var(--cd-ink); line-height: 1.45; }
        .dr-badge { display: inline-block; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.04em;
                    color: var(--cd-brand); background: var(--cd-brand-soft); border-radius: 999px;
                    padding: 0.12rem 0.55rem; margin-bottom: 0.3rem; }
        .dr-badge-off { color: var(--cd-muted); background: #EFF1F5; font-weight: 600; }
        .tr-row { display: flex; gap: 0.5rem; align-items: flex-start; padding: 0.35rem 0;
                  border-bottom: 1px solid var(--cd-border); }
        .tr-row:last-child { border-bottom: none; }
        .tr-n { flex: 0 0 auto; font-size: 0.74rem; font-weight: 700; color: var(--ev-estimated);
                background: var(--ev-estimated-bg); border-radius: 999px; padding: 0.05rem 0.4rem; }
        .tr-tool { font-size: 0.82rem; color: var(--cd-ink); line-height: 1.4; }
        .tr-for { font-size: 0.74rem; color: var(--cd-muted); margin-top: 0.1rem; }
        .tr-head { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
                   color: var(--cd-muted); margin: 0.6rem 0 0.1rem; }
        [class*="st-key-evcard_"] [data-testid="stMarkdownContainer"] p { margin-bottom: 0; }
        /* Streamlit pulls each markdown block up by a paragraph's margin (-1rem);
           these blocks have none, so the pull made the next row overlap them. */
        [class*="st-key-evcard_"] [data-testid="stMarkdownContainer"] { margin-bottom: 0 !important; }
        [class*="st-key-evhead_"] { align-items: center; }
        [class*="st-key-evhead_"] [data-testid="stCheckbox"] label p,
        [class*="st-key-evhead_"] [data-testid="stWidgetLabel"] p { font-size: 0.78rem; color: var(--cd-muted); }
        .ev-title { font-size: 0.7rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
                    color: var(--cd-muted); margin-right: 0.5rem; }
        .ev-chips { display: flex; flex-wrap: wrap; gap: 0.3rem 0.35rem; align-items: center; }
        .ev-title { display: inline-flex; align-items: center; }
        /* The (?) after a heading, drawn like Streamlit's help icon; its tip opens below. */
        .ev-help { position: relative; display: inline-flex; align-items: center; justify-content: center;
                   width: 0.95rem; height: 0.95rem; margin-left: 0.35rem; border: 1.3px solid #9AA0AE;
                   border-radius: 50%; color: #7A8090; font-size: 0.62rem; font-weight: 700; letter-spacing: 0;
                   text-transform: none; cursor: help; outline: none; }
        .ev-help:hover, .ev-help:focus { border-color: var(--cd-brand); color: var(--cd-brand); }
        .ev-tip { visibility: hidden; opacity: 0; transition: opacity 0.12s ease; position: absolute; top: 1.35rem;
                  left: -0.6rem; z-index: 1000; width: min(33rem, 78vw); padding: 0.7rem 0.9rem;
                  background: var(--cd-surface); color: var(--cd-ink); border: 1px solid var(--cd-border);
                  border-radius: 0.55rem; box-shadow: 0 10px 28px rgba(16, 24, 40, 0.14);
                  font-size: 0.82rem; font-weight: 400; line-height: 1.5; letter-spacing: normal;
                  text-transform: none; text-align: left; white-space: normal; cursor: default; }
        .ev-tip ul { margin: 0.35rem 0 0.45rem 1.1rem; padding: 0; }
        .ev-tip li { margin: 0.12rem 0; }
        .ev-help:hover .ev-tip, .ev-help:focus .ev-tip, .ev-help:focus-within .ev-tip { visibility: visible; opacity: 1; }
        .ev-chip { display: inline-flex; align-items: center; gap: 0.3rem; border-radius: 999px;
                   padding: 0.08rem 0.55rem; font-size: 0.78rem; font-weight: 600; line-height: 1.5;
                   white-space: nowrap; }
        .ev-chip .ev-n { font-variant-numeric: tabular-nums; }
        .ev-dot { width: 0.5rem; height: 0.5rem; border-radius: 50%; display: inline-block; }
        .ev-reading { display: flex; gap: 0.5rem; align-items: center; font-size: 0.86rem; color: var(--cd-ink);
                      line-height: 1.45; min-height: 2rem; }
        .ev-reading > span:last-child { min-width: 0; overflow-wrap: anywhere; }
        [class*="st-key-evrow_"] [data-testid="stColumn"]:last-child label p { white-space: nowrap; }
        /* Narrow: the switch moves to its own line, on the right, rather than crowd the text. */
        [class*="st-key-evrow_"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; row-gap: 0.1rem;
                                                                     column-gap: 1rem; }
        [class*="st-key-evrow_"] [data-testid="stColumn"]:first-child { flex: 1 1 20rem !important; min-width: 0 !important; }
        [class*="st-key-evrow_"] [data-testid="stColumn"]:last-child { flex: 0 0 auto !important; width: auto !important;
                                                                       min-width: max-content !important; margin-left: auto; }
        [class*="st-key-evrow_"] { border-top: 1px solid var(--cd-border); padding-top: 0.3rem; margin-top: 0.05rem; }
        .ev-figs { display: flex; flex-wrap: wrap; gap: 0.25rem 0.3rem; }
        .ev-fig { font-variant-numeric: tabular-nums; font-weight: 600; font-size: 0.8rem; color: var(--cd-ink);
                  background: #F6F7FA; border: 1px solid var(--cd-border); border-radius: 0.35rem;
                  padding: 0.02rem 0.4rem; white-space: nowrap; cursor: help; }
        .ev-fig.ev-flag { border-color: var(--ev-unsupported); color: var(--ev-unsupported); background: var(--ev-unsupported-bg); }
        .ev-table td:first-child { width: 8.5rem; white-space: nowrap; }
        .ev-table td.ev-src { width: 30%; }
        .ev-reading .ev-title { flex-shrink: 0; }
        .ev-table { width: 100%; border-collapse: collapse; font-size: 0.82rem; margin: 0.2rem 0 0.6rem; }
        .ev-table td { padding: 0.32rem 0.45rem; border-bottom: 1px solid var(--cd-border); vertical-align: top; }
        .ev-table tr:last-child td { border-bottom: none; }
        .ev-table .ev-src { color: var(--cd-muted); font-size: 0.76rem; }
        .ev-table .ev-what { color: var(--cd-ink); }
        .ev-table .ev-arrow { color: var(--cd-muted); padding: 0 0.25rem; }
        .ev-sub { font-size: 0.74rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
                  color: var(--cd-muted); margin: 0.35rem 0 0.1rem; }
        .ev-legend { font-size: 0.76rem; color: var(--cd-muted); margin-bottom: 0.4rem; }
        /* The switch sits on the right edge of the reading-check row. */
        [class*="st-key-evrow_"] [data-testid="stColumn"]:last-child [data-testid="stElementContainer"] {
            display: flex; justify-content: flex-end; }
        [class*="st-key-evrow_"] [data-testid="stColumn"]:last-child label { gap: 0.4rem; }
        .ev-concern { color: var(--ev-unsupported); background: var(--ev-unsupported-bg); }
        .ev-none { font-size: 0.8rem; color: var(--cd-muted); font-style: italic; }
        /* Details: anything worth checking first, then the tabs. */
        .ev-concerns { border-left: 3px solid var(--ev-unsupported); background: var(--ev-unsupported-bg);
                       border-radius: 0.5rem; padding: 0.45rem 0.75rem 0.3rem; margin: 0.1rem 0 0.6rem; }
        .ev-concerns .ev-sub { margin-top: 0; color: var(--ev-unsupported); }
        .ev-concerns ul { margin: 0.15rem 0 0.2rem 1.1rem; padding: 0; }
        .ev-concerns li { font-size: 0.84rem; color: var(--cd-ink); margin: 0.1rem 0; line-height: 1.45; }
        [class*="st-key-evcard_"] [data-baseweb="tab-list"] { gap: 1.1rem; }
        [class*="st-key-evcard_"] [data-baseweb="tab"] p { font-size: 0.84rem; font-weight: 600; }
        [class*="st-key-evcard_"] [data-baseweb="tab-panel"] { padding-top: 0.6rem; }
        .ev-step { display: flex; gap: 0.6rem; align-items: flex-start; padding: 0.45rem 0;
                   border-bottom: 1px solid var(--cd-border); }
        .ev-step:last-child { border-bottom: none; }
        .ev-stepno { flex: 0 0 1.4rem; height: 1.4rem; border-radius: 50%; background: var(--cd-brand-soft);
                     color: var(--cd-brand); font-size: 0.74rem; font-weight: 700; display: inline-flex;
                     align-items: center; justify-content: center; margin-top: 0.05rem; }
        .ev-stepbody { flex: 1 1 auto; min-width: 0; }
        .ev-steptitle { display: flex; align-items: center; gap: 0.45rem; font-size: 0.86rem; color: var(--cd-ink); }
        .ev-ok { color: var(--ev-proved); font-weight: 700; }
        .ev-bad { color: var(--ev-unsupported); font-weight: 700; }
        .ev-dur { color: var(--cd-muted); font-size: 0.78rem; }
        .ev-args { display: flex; flex-wrap: wrap; gap: 0.25rem; margin-top: 0.3rem; }
        code.ev-arg { font-size: 0.74rem; color: var(--cd-ink); background: #F6F7FA; border: 1px solid var(--cd-border);
                      border-radius: 0.3rem; padding: 0.02rem 0.35rem; white-space: nowrap; }
        .ev-carried, .ev-err { font-size: 0.78rem; color: var(--cd-muted); margin-top: 0.3rem;
                               display: flex; flex-wrap: wrap; gap: 0.25rem; align-items: center; }
        .ev-err { color: var(--ev-unsupported); }
        .ev-limits { margin: 0 0 0.3rem 1.1rem; padding: 0; }
        .ev-limits li { font-size: 0.82rem; color: var(--cd-muted); margin: 0.15rem 0; line-height: 1.45; }
        /* Figures marked in the answer text. */
        .cd-ev { border-bottom: 2px solid currentColor; padding: 0 0.08rem; border-radius: 0.15rem; cursor: help; }
        .cd-ev-proved, .ev-chip-proved { color: var(--ev-proved); background: var(--ev-proved-bg); }
        .ev-chip-proved .ev-dot { background: var(--ev-proved); }
        .cd-ev-power_flow, .ev-chip-power_flow { color: var(--ev-power_flow); background: var(--ev-power_flow-bg); }
        .ev-chip-power_flow .ev-dot { background: var(--ev-power_flow); }
        .cd-ev-optimised, .ev-chip-optimised { color: var(--ev-optimised); background: var(--ev-optimised-bg); }
        .ev-chip-optimised .ev-dot { background: var(--ev-optimised); }
        .cd-ev-estimated, .ev-chip-estimated { color: var(--ev-estimated); background: var(--ev-estimated-bg); }
        .ev-chip-estimated .ev-dot { background: var(--ev-estimated); }
        .cd-ev-input, .ev-chip-input { color: var(--ev-input); background: var(--ev-input-bg); }
        .ev-chip-input .ev-dot { background: var(--ev-input); }
        .cd-ev-derived, .ev-chip-derived { color: var(--ev-derived); background: var(--ev-derived-bg); }
        .ev-chip-derived .ev-dot { background: var(--ev-derived); }
        .cd-ev-interpretation, .ev-chip-interpretation { color: var(--ev-interpretation); background: var(--ev-interpretation-bg); }
        .ev-chip-interpretation .ev-dot { background: var(--ev-interpretation); }
        .cd-ev-advice, .ev-chip-advice { color: var(--ev-advice); background: var(--ev-advice-bg); }
        .ev-chip-advice .ev-dot { background: var(--ev-advice); }
        .cd-ev-unsupported, .ev-chip-unsupported { color: var(--ev-unsupported); background: var(--ev-unsupported-bg); }
        .ev-chip-unsupported .ev-dot { background: var(--ev-unsupported); }
        /* Green holds, grey shifts, amber depends on the reading; red stays for what needs checking. */
        .ev-holds { color: var(--ev-proved); background: var(--ev-proved-bg); }
        .ev-shifts { color: var(--ev-input); background: var(--ev-input-bg); }
        .ev-changes { color: var(--ev-estimated); background: var(--ev-estimated-bg); }
        .ev-failed { color: var(--ev-input); background: var(--ev-input-bg); }
        @media (max-width: 900px) {
            .conductor-brand-title {
                font-size: 2rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )



def _render_brand_block(title: str, caption: str | None = None, *, image_width: int = 140) -> None:
    """Render the shared logo + title treatment used across the app."""
    logo_uri = _image_as_data_uri(_LOGO_PATH)
    st.markdown(
        f"""
        <div class="conductor-brand">
            <img src="{logo_uri}" alt="{_BRAND_NAME} logo" style="width:{image_width}px;" />
            <div class="conductor-brand-text">
                <h1 class="conductor-brand-title">{title}</h1>
                {f'<p class="conductor-brand-tagline">{caption}</p>' if caption else ''}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

