"""Streamlit frontend for the Intelligent Document Q&A assistant."""

from __future__ import annotations

import html
import json
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import quote

import requests
import streamlit as st


def _config_value(name: str, default: str) -> str:
    """Read a setting from environment variables, then Streamlit secrets.

    Local runs use ``.env`` / environment variables. Streamlit Community
    Cloud exposes configured secrets through ``st.secrets``, so support both.
    """
    value = os.getenv(name)
    if value:
        return value
    try:
        secret = st.secrets[name]
    except Exception:
        return default
    return str(secret) if secret else default


# (connect, read) seconds. The read window is generous so a cold sleeping
# backend (free hosts wake in 30-60 s) can answer the first request.
# Free hosts cold-start in ~50 s, so the read timeout must cover wake-up plus
# generation, not just the request itself.
REQUEST_TIMEOUT = (10, 120)
LONG_REQUEST_TIMEOUT = (15, 600)
UPLOAD_TIMEOUT = 300
# Read timeout for SSE: if no token arrives for this long the stream is treated as
# stalled and the answer is retried over the non-streaming endpoint.
STREAM_TIMEOUT = (15, 90)
SIDEBAR_STATE_PATH = Path(__file__).resolve().parent.parent / "storage" / "sidebar_state.json"

st.set_page_config(
    page_title="DocuMind · Intelligent Document Q&A",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Public URL of the FastAPI service. Set BACKEND_URL as a Streamlit Cloud secret
# (or an environment variable / .env entry locally).
API_BASE = _config_value("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")

# Remote backends (Streamlit Cloud -> hosted API) buffer or stall SSE streams, so
# streamed answers are opt-in there and default to the non-streaming path.
_LOCAL_BACKEND = any(
    host in API_BASE for host in ("127.0.0.1", "localhost", "0.0.0.0")
)


# --------------------------------------------------------------------------- API
class ApiError(Exception):
    """Client-safe API error."""

    def __init__(self, message: str, status: int = 0, code: str = "request_failed") -> None:
        self.message = message
        self.status = status
        self.code = code
        super().__init__(message)


def _error_from_response(response: requests.Response) -> ApiError:
    try:
        payload = response.json()
        message = str(payload.get("detail") or f"Request failed ({response.status_code})")
        code = str(payload.get("code") or "request_failed")
    except ValueError:
        message = f"Request failed ({response.status_code})"
        code = "request_failed"
    return ApiError(message, response.status_code, code)


def api_request(method: str, path: str, **kwargs: Any) -> Any:
    """Call the backend and normalise error handling."""
    timeout = kwargs.pop("timeout", REQUEST_TIMEOUT)
    try:
        response = requests.request(
            method, f"{API_BASE}{path}", timeout=timeout, **kwargs
        )
    except requests.RequestException as exc:
        raise ApiError(
            "Cannot reach the backend. Make sure it is running on " + API_BASE
        ) from exc
    if response.status_code >= 400:
        raise _error_from_response(response)
    if response.status_code == 204 or not response.content:
        return None
    try:
        return response.json()
    except ValueError as exc:
        raise ApiError("The backend returned an invalid response.") from exc


@st.cache_data(ttl=20, show_spinner=False)
def fetch_config() -> dict[str, Any]:
    return api_request("GET", "/config")


@st.cache_data(ttl=20, show_spinner=False)
def fetch_providers() -> dict[str, Any]:
    return api_request("GET", "/providers")


def fetch_documents() -> list[dict[str, Any]]:
    return api_request("GET", "/documents") or []


def fetch_sessions(limit: int = 100) -> list[dict[str, Any]]:
    return api_request("GET", "/chat/sessions", params={"limit": limit}) or []


def fetch_health() -> dict[str, Any] | None:
    try:
        return api_request("GET", "/health")
    except ApiError:
        return None


def upload_documents(files: list[Any]) -> dict[str, Any]:
    mime_by_extension = {
        ".pdf": "application/pdf",
        ".txt": "text/plain",
        ".csv": "text/csv",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    }
    payload = []
    for uploaded in files:
        extension = os.path.splitext(uploaded.name)[1].lower()
        mime = uploaded.type or mime_by_extension.get(extension, "application/octet-stream")
        payload.append(("files", (uploaded.name, uploaded.getvalue(), mime)))
    try:
        response = requests.post(
            f"{API_BASE}/documents/upload", files=payload, timeout=UPLOAD_TIMEOUT
        )
    except requests.RequestException as exc:
        raise ApiError("Upload failed: the backend is unreachable.") from exc
    try:
        body = response.json()
    except ValueError as exc:
        raise ApiError("The upload response could not be read.") from exc
    if response.status_code >= 400 and "results" not in body:
        raise _error_from_response(response)
    return body


def delete_document(document_id: str) -> None:
    api_request("DELETE", f"/documents/{document_id}")


def load_session(session_id: str) -> list[dict[str, Any]]:
    detail = api_request("GET", f"/chat/sessions/{session_id}")
    messages: list[dict[str, Any]] = []
    for message in detail.get("messages", []):
        messages.append(
            {
                "role": message["role"],
                "content": message["content"],
                "sources": message.get("sources") or [],
                "retrieval": message.get("retrieval"),
                "provider": message.get("provider"),
                "model": message.get("model"),
                "latency_ms": message.get("latency_ms"),
                "insufficient_context": message.get("insufficient_context", False),
                "warnings": [],
            }
        )
    return messages


def persist_chat_scope() -> None:
    """Keep the attachment scope in the URL so a reload preserves it."""
    document_ids = st.session_state.get("chat_doc_ids") or []
    if document_ids:
        st.query_params["scope"] = ",".join(str(document_id) for document_id in document_ids)
    elif "scope" in st.query_params:
        del st.query_params["scope"]


def restore_scope_from_url(messages: list[dict[str, Any]]) -> None:
    """Restore an attachment scope saved in the URL, with names from sources."""
    raw_scope = st.query_params.get("scope")
    if not raw_scope:
        return
    document_ids = [part.strip() for part in str(raw_scope).split(",") if part.strip()]
    if not document_ids:
        return
    names: dict[str, str] = {}
    for message in messages:
        for source in message.get("sources") or []:
            document_id = str(source.get("document_id") or "")
            if document_id in document_ids and document_id not in names:
                names[document_id] = str(source.get("filename") or "document")
    st.session_state.chat_doc_ids = document_ids
    st.session_state.chat_doc_names = names


def sync_chat_scope(documents: list[dict[str, Any]]) -> None:
    """Drop deleted documents from scope and refresh display names."""
    document_ids = list(st.session_state.get("chat_doc_ids") or [])
    if not document_ids:
        return
    names = {str(doc["id"]): str(doc["original_filename"]) for doc in documents}
    kept = [document_id for document_id in document_ids if document_id in names]
    if kept != document_ids:
        st.session_state.chat_doc_ids = kept
        persist_chat_scope()
    st.session_state.chat_doc_names = {
        document_id: names[document_id] for document_id in kept
    }


def clear_backend_messages(session_id: str) -> None:
    api_request("DELETE", f"/chat/sessions/{session_id}/messages")


def rename_conversation(session_id: str, title: str) -> dict[str, Any]:
    return api_request("PATCH", f"/chat/sessions/{session_id}", json={"title": title})


def delete_conversation(session_id: str) -> None:
    api_request("DELETE", f"/chat/sessions/{session_id}")


# ------------------------------------------------------------- sidebar prefs
def _read_sidebar_state() -> dict[str, Any]:
    try:
        raw = json.loads(SIDEBAR_STATE_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def save_sidebar_preferences() -> None:
    """Persist local-only UI preferences (theme, density, pins, archive)."""
    payload = {
        "theme": st.session_state.get("theme_mode", "light"),
        "compact": bool(st.session_state.get("sidebar_compact", False)),
        "pinned": sorted(str(item) for item in st.session_state.get("pinned_sessions", [])),
        "archived": sorted(str(item) for item in st.session_state.get("archived_sessions", [])),
    }
    try:
        SIDEBAR_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = SIDEBAR_STATE_PATH.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(SIDEBAR_STATE_PATH)
    except OSError:
        # Preferences are a convenience; never break the app over them.
        pass


def load_sidebar_preferences() -> None:
    if st.session_state.get("_sidebar_prefs_loaded"):
        return
    st.session_state["_sidebar_prefs_loaded"] = True
    saved = _read_sidebar_state()
    if saved.get("theme") in {"light", "dark"}:
        st.session_state.theme_mode = saved["theme"]
    st.session_state.sidebar_compact = bool(saved.get("compact", False))
    st.session_state.pinned_sessions = [
        str(item) for item in saved.get("pinned", []) if str(item).strip()
    ]
    st.session_state.archived_sessions = [
        str(item) for item in saved.get("archived", []) if str(item).strip()
    ]


def _toggle_membership(key: str, session_id: str) -> None:
    current = [str(item) for item in st.session_state.get(key, [])]
    if session_id in current:
        current.remove(session_id)
    else:
        current.append(session_id)
    st.session_state[key] = current
    save_sidebar_preferences()


def _session_moment(session: dict[str, Any]) -> datetime | None:
    raw = str(session.get("updated_at") or session.get("created_at") or "")
    if not raw:
        return None
    try:
        moment = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment.astimezone() if moment.tzinfo else moment


def group_sessions(
    sessions: list[dict[str, Any]],
    pinned_ids: set[str],
    archived_ids: set[str],
    view: str,
    query: str,
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    """Split conversations into pinned and date buckets for the sidebar."""
    today = datetime.now().astimezone().date()
    needle = query.strip().lower()
    pinned: list[dict[str, Any]] = []
    groups: dict[str, list[dict[str, Any]]] = {
        "Today": [],
        "Yesterday": [],
        "Previous 7 Days": [],
        "Older": [],
    }
    for session in sessions:
        session_id = str(session.get("id") or "")
        if not session_id:
            continue
        title = str(session.get("title") or "Conversation")
        is_archived = session_id in archived_ids
        if view == "archived":
            if not is_archived:
                continue
        elif is_archived:
            continue
        if view == "favorites" and session_id not in pinned_ids:
            continue
        if needle and needle not in title.lower():
            continue
        if session_id in pinned_ids and view != "archived":
            pinned.append(session)
            continue
        moment = _session_moment(session)
        age = (today - moment.date()).days if moment else 10_000
        if age <= 0:
            groups["Today"].append(session)
        elif age == 1:
            groups["Yesterday"].append(session)
        elif age <= 7:
            groups["Previous 7 Days"].append(session)
        else:
            groups["Older"].append(session)
    return pinned, groups


# ---------------------------------------------------------------- sidebar icons
LUCIDE_ICONS: dict[str, str] = {
    "plus": '<path d="M5 12h14"/><path d="M12 5v14"/>',
    "message-square": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "file-text": (
        '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
        '<path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/><path d="M10 9H8"/>'
    ),
    "book-open": (
        '<path d="M12 7v14"/><path d="M3 18a1 1 0 0 1-1-1V4a1 1 0 0 1 1-1h5a4 4 0 0 1 4 4'
        ' 4 4 0 0 1 4-4h5a1 1 0 0 1 1 1v13a1 1 0 0 1-1 1h-6a3 3 0 0 0-3 3 3 3 0 0 0-3-3z"/>'
    ),
    "bot": (
        '<path d="M12 8V4H8"/><rect width="16" height="12" x="4" y="8" rx="2"/>'
        '<path d="M2 14h2"/><path d="M20 14h2"/><path d="M15 13v2"/><path d="M9 13v2"/>'
    ),
    "layout-grid": (
        '<rect width="7" height="7" x="3" y="3" rx="1"/><rect width="7" height="7" x="14" y="3" rx="1"/>'
        '<rect width="7" height="7" x="14" y="14" rx="1"/><rect width="7" height="7" x="3" y="14" rx="1"/>'
    ),
    "star": '<path d="M12 2l3.09 6.26L22 9.27l-5 4.87L18.18 21 12 17.77 5.82 21 7 14.14l-5-4.87 6.91-1.01z"/>',
    "archive": (
        '<rect width="20" height="5" x="2" y="3" rx="1"/>'
        '<path d="M4 8v11a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8"/><path d="M10 12h4"/>'
    ),
    "panel-left": '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M9 3v18"/>',
    "moon": '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    "sun": (
        '<circle cx="12" cy="12" r="4"/><path d="M12 2v2"/><path d="M12 20v2"/>'
        '<path d="m4.93 4.93 1.41 1.41"/><path d="m17.66 17.66 1.41 1.41"/>'
        '<path d="M2 12h2"/><path d="M20 12h2"/><path d="m6.34 17.66-1.41 1.41"/>'
        '<path d="m19.07 4.93-1.41 1.41"/>'
    ),
    "settings": (
        '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25'
        'a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0'
        ' .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09'
        'a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1'
        ' 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0'
        ' 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08'
        'a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08'
        'a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0'
        ' .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0'
        'l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/>'
    ),
    "help-circle": (
        '<circle cx="12" cy="12" r="10"/><path d="M9.09 9a3 3 0 0 1 5.83 1'
        'c0 2-3 3-3 3"/><path d="M12 17h.01"/>'
    ),
}

_NAV_ICONS: dict[str, str] = {
    "sb-new-chat": "plus",
    "sbnav-history": "message-square",
    "sbnav-documents": "file-text",
    "sbnav-knowledge": "book-open",
    "sbnav-agents": "bot",
    "sbnav-workspaces": "layout-grid",
    "sbnav-favorites": "star",
    "sbnav-archived": "archive",
    "sb-collapse": "panel-left",
    "sb-settings": "settings",
    "sb-help": "help-circle",
}


def _icon_rule(prefix: str, icon_name: str) -> str:
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        'stroke="black" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
        f"{LUCIDE_ICONS[icon_name]}</svg>"
    )
    url = f'url("data:image/svg+xml,{quote(svg, safe="")}")'
    return (
        f'[class*="st-key-{prefix}"] button::before {{'
        ' content: ""; width: 17px; height: 17px; flex: 0 0 17px; margin-right: 9px;'
        " background-color: currentColor; display: inline-block;"
        f" -webkit-mask: {url} center / contain no-repeat;"
        f" mask: {url} center / contain no-repeat;"
        " }"
    )


def sidebar_icon_css(theme: str) -> str:
    rules = [_icon_rule(prefix, icon) for prefix, icon in _NAV_ICONS.items()]
    rules.append(_icon_rule("sb-theme", "sun" if theme == "dark" else "moon"))
    return "<style>" + "\n".join(rules) + "</style>"


def document_download_url(document_id: str) -> str:
    return f"{API_BASE}/documents/{document_id}/download"


def fetch_preview(
    document_id: str,
    *,
    page: int | None = None,
    max_pages: int = 5,
    highlight: str | None = None,
) -> dict[str, Any]:
    params: dict[str, Any] = {"max_pages": max_pages}
    if page is not None:
        params["page"] = page
    if highlight:
        params["highlight"] = highlight[:500]
    return api_request(
        "GET", f"/documents/{document_id}/preview", params=params, timeout=60
    )


def request_summary(payload: dict[str, Any]) -> dict[str, Any]:
    return api_request("POST", "/summaries", json=payload, timeout=LONG_REQUEST_TIMEOUT)


def request_comparison(payload: dict[str, Any]) -> dict[str, Any]:
    return api_request("POST", "/comparisons", json=payload, timeout=LONG_REQUEST_TIMEOUT)


def fetch_datasets() -> list[dict[str, Any]]:
    return api_request("GET", "/evaluations/datasets") or []


def fetch_dataset(dataset_id: str) -> dict[str, Any]:
    return api_request("GET", f"/evaluations/datasets/{dataset_id}")


def create_dataset(payload: dict[str, Any]) -> dict[str, Any]:
    return api_request("POST", "/evaluations/datasets", json=payload)


def add_dataset_cases(dataset_id: str, cases: list[dict[str, Any]]) -> dict[str, Any]:
    return api_request(
        "POST", f"/evaluations/datasets/{dataset_id}/cases", json={"cases": cases}
    )


def delete_dataset(dataset_id: str) -> None:
    api_request("DELETE", f"/evaluations/datasets/{dataset_id}")


def run_evaluation(dataset_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    return api_request(
        "POST",
        f"/evaluations/datasets/{dataset_id}/runs",
        json=payload,
        timeout=LONG_REQUEST_TIMEOUT,
    )


def fetch_runs(dataset_id: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
    params: dict[str, Any] = {"limit": limit}
    if dataset_id:
        params["dataset_id"] = dataset_id
    return api_request("GET", "/evaluations/runs", params=params) or []


def fetch_run(run_id: str) -> dict[str, Any]:
    return api_request("GET", f"/evaluations/runs/{run_id}")


def _iter_sse(response: requests.Response) -> Iterator[tuple[str, dict[str, Any]]]:
    """Parse a Server-Sent Events response into (event, data) pairs."""
    event_name = "message"
    data_lines: list[str] = []
    for raw_line in response.iter_lines(decode_unicode=True):
        line = raw_line or ""
        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                try:
                    yield event_name, json.loads(payload)
                except json.JSONDecodeError:
                    yield "error", {"message": "Malformed stream event."}
            event_name = "message"
            data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line.split(":", 1)[1].strip()
        elif line.startswith("data:"):
            data_lines.append(line.split(":", 1)[1].lstrip())
    if data_lines:
        try:
            yield event_name, json.loads("\n".join(data_lines))
        except json.JSONDecodeError:
            yield "error", {"message": "Malformed stream event."}


# ------------------------------------------------------------------------ state
def init_state() -> None:
    defaults: dict[str, Any] = {
        "messages": [],
        "session_id": None,
        "focus_docs": [],
        "chat_doc_ids": [],
        "chat_doc_names": {},
        "pending_delete": None,
        "pending_prompt": None,
        "upload_report": None,
        "uploader_key": 0,
        "session_loaded": False,
        "tool_mode": "chat",
        "preview_doc_id": None,
        "preview_request": None,
        "preview_result": None,
        "summary_result": None,
        "comparison_result": None,
        "eval_result": None,
        "eval_history_run": None,
        "pending_delete_session": None,
        "theme_mode": "light",
        "sidebar_compact": False,
        "sidebar_page": "chat",
        "sidebar_search": "",
        "upload_report_origin": "sidebar",
        "pinned_sessions": [],
        "archived_sessions": [],
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    load_sidebar_preferences()


def restore_session_from_url() -> None:
    if st.session_state.session_loaded:
        return
    st.session_state.session_loaded = True
    session_id = st.query_params.get("session")
    if not session_id:
        return
    try:
        messages = load_session(str(session_id))
    except ApiError:
        st.query_params.clear()
        return
    st.session_state.session_id = str(session_id)
    st.session_state.messages = messages
    restore_scope_from_url(messages)
    st.session_state.focus_docs = []


def _set_session(session_id: str) -> None:
    st.session_state.session_id = session_id
    st.query_params["session"] = session_id


def _reset_chat(delete_backend: bool = False) -> None:
    if delete_backend and st.session_state.session_id:
        try:
            clear_backend_messages(st.session_state.session_id)
        except ApiError as exc:
            st.warning(exc.message)
    st.session_state.messages = []
    st.session_state.session_id = None
    st.session_state.chat_doc_ids = []
    st.session_state.chat_doc_names = {}
    st.session_state.tool_mode = "chat"
    st.session_state.preview_request = None
    st.session_state.preview_result = None
    st.query_params.clear()


def open_conversation(session_id: str) -> None:
    """Load a saved conversation into the chat area."""
    try:
        messages = load_session(session_id)
    except ApiError as exc:
        st.error(exc.message)
        return
    st.session_state.messages = messages
    st.session_state.chat_doc_ids = []
    st.session_state.chat_doc_names = {}
    persist_chat_scope()
    st.session_state.focus_docs = []
    st.session_state.tool_mode = "chat"
    st.session_state.sidebar_page = "chat"
    _set_session(session_id)
    st.rerun()


def forget_session_preferences(session_id: str) -> None:
    """Drop local-only pin/archive flags for a deleted conversation."""
    for key in ("pinned_sessions", "archived_sessions"):
        current = [str(item) for item in st.session_state.get(key, [])]
        st.session_state[key] = [item for item in current if item != session_id]
    save_sidebar_preferences()


# ------------------------------------------------------------------------- styles
def inject_styles() -> None:
    st.markdown(
        """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
      html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
      }
      [data-testid="stAppViewContainer"] { background: #ffffff; }
      [data-testid="stHeader"] { background: transparent; height: 0; }
      [data-testid="stToolbar"], #MainMenu, footer { display: none; }
      .block-container {
        max-width: 840px; padding: 1.1rem 2rem 1.5rem 2rem;
      }
      .block-container:has([data-testid="stChatMessage"]) {
        padding-bottom: 7rem;
      }

      /* ------------------------------------------------------------- sidebar */
      section[data-testid="stSidebar"] {
        width: 264px !important; min-width: 264px !important; max-width: 264px !important;
        background: #fbfbfc; border-right: 1px solid #e9e9ec;
        transition: width 0.18s ease, min-width 0.18s ease;
      }
      section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        background: #fbfbfc; overflow-x: hidden;
      }
      /* Keep the workspace sidebar present in every state and viewport.
         Streamlit can slide the sidebar off-canvas on narrow windows and hide
         its reopen control, which looks like "no sidebar". These rules force
         it back on-screen so the workspace can never disappear. */
      section[data-testid="stSidebar"],
      section[data-testid="stSidebar"][data-collapsed="true"] {
        display: block !important;
        visibility: visible !important;
        position: relative !important;
        left: 0 !important;
        right: auto !important;
        margin-left: 0 !important;
        transform: none !important;
        width: 264px !important;
        min-width: 264px !important;
        max-width: 264px !important;
      }
      section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
      section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        display: block !important;
        visibility: visible !important;
      }
      [data-testid="stSidebarCollapsedControl"] { display: none !important; }
      section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {
        display: none;
      }
      [data-testid="stSidebarUserContent"] { width: 244px !important; padding: 0.55rem 0.62rem 0.7rem 0.62rem; overflow-x: hidden; }
      [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] { gap: 0.42rem; }
      .brand { display: flex; align-items: center; gap: 0.6rem; min-width: 0; }
      .brand-mark {
        width: 30px; height: 30px; border-radius: 9px; background: #111827;
        color: #ffffff; display: flex; align-items: center; justify-content: center;
        font-size: 0.8rem; font-weight: 700; letter-spacing: -0.03em; flex: 0 0 30px;
      }
      .brand-name {
        font-size: 0.88rem; font-weight: 650; color: #111827;
        letter-spacing: -0.015em; line-height: 1.15;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }
      .brand-sub { font-size: 0.62rem; color: #9ca3af; margin-top: 0.08rem; line-height: 1.1; }
      .conn {
        display: flex; align-items: center; gap: 0.4rem; font-size: 0.66rem;
        color: #8b8b93; margin: 0.45rem 0 0.55rem 0.2rem;
      }
      .dot { width: 6px; height: 6px; border-radius: 50%; display: inline-block; flex: 0 0 6px; }
      .dot-ok { background: #22c55e; }
      .dot-warn { background: #f59e0b; }
      .dot-err { background: #ef4444; }

      .side-label {
        font-size: 0.63rem; font-weight: 600; color: #9ca3af;
        text-transform: uppercase; letter-spacing: 0.07em;
        margin: 0.9rem 0 0.3rem 0.15rem;
      }
      .side-foot { font-size: 0.62rem; color: #a1a1aa; margin-top: 0.7rem; line-height: 1.5; }

      .doc-row {
        display: flex; gap: 0.5rem; align-items: center;
        padding: 0.38rem 0.42rem; border-radius: 8px; min-width: 0;
      }
      .doc-row:hover { background: #f2f2f4; }
      .doc-icon { font-size: 0.82rem; color: #6b7280; flex: 0 0 auto; }
      .doc-main { min-width: 0; }
      .doc-name {
        font-size: 0.74rem; font-weight: 500; color: #27272a;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }
      .doc-meta {
        font-size: 0.62rem; color: #9ca3af; margin-top: 0.1rem;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }
      .doc-dot { width: 5px; height: 5px; border-radius: 50%; display: inline-block; margin-right: 0.25rem; }
      .doc-dot.ready { background: #22c55e; }
      .doc-dot.failed { background: #ef4444; }
      .doc-dot.processing { background: #f59e0b; }
      .doc-warn { font-size: 0.6rem; color: #b45309; margin-top: 0.12rem; }

      [data-testid="stSidebar"] [data-testid="stExpander"] {
        border: none; background: transparent; border-radius: 9px;
      }
      [data-testid="stSidebar"] [data-testid="stExpander"] details {
        border: 1px solid #ececee; border-radius: 9px; background: #ffffff;
      }
      [data-testid="stSidebar"] [data-testid="stExpander"] summary {
        font-size: 0.73rem; color: #52525b; padding: 0.4rem 0.55rem;
        background: transparent; border-radius: 8px;
      }
      [data-testid="stSidebar"] [data-testid="stExpander"] summary:hover,
      [data-testid="stSidebar"] [data-testid="stExpander"] summary:focus {
        background: #f4f4f6; color: #111827;
      }
      [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        padding: 0.7rem 0.45rem; border-radius: 8px; border: 1px dashed #d9d9de;
        background: #fafafa;
      }
      [data-testid="stSidebar"] [data-testid="stFileUploaderDropzoneInstructions"] span {
        font-size: 0.66rem;
      }
      [data-testid="stSidebar"] .stButton > button {
        font-size: 0.75rem; padding: 0.35rem 0.55rem; border-radius: 8px;
      }

      /* -------------------------------------------------------------- buttons */
      div.stButton > button, div.stPopover > button {
        border-radius: 11px; font-weight: 500; font-size: 0.83rem;
        border: 1px solid #e4e4e7; background: #ffffff; color: #27272a;
        box-shadow: none; transition: background 0.12s ease, border-color 0.12s ease;
      }
      div.stButton > button:hover, div.stPopover > button:hover {
        background: #f4f4f5; border-color: #d4d4d8; color: #111827;
      }
      div.stButton > button[kind="primary"] {
        background: #111827; border-color: #111827; color: #ffffff;
      }
      div.stButton > button[kind="primary"]:hover {
        background: #000000; border-color: #000000; color: #ffffff;
      }
      div.stButton > button:focus:not(:active) { border-color: #a1a1aa; color: #111827; }

      /* ------------------------------------------------------------- messages */
      [data-testid="stChatMessage"] {
        background: transparent; border: none; box-shadow: none;
        padding: 0.4rem 0; gap: 0.7rem; align-items: flex-start;
      }
      [data-testid="stChatMessage"] > div[aria-hidden="true"] {
        width: 30px; height: 30px; border-radius: 50%; background: #111827;
        color: #ffffff; display: flex; align-items: center; justify-content: center;
        font-size: 0.7rem; font-weight: 700; flex: 0 0 30px; margin-top: 0.1rem;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) {
        flex-direction: row-reverse; padding-left: 14%;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) > div[aria-hidden="true"] {
        display: none;
      }
      [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) [data-testid="stChatMessageContent"] {
        background: #f4f4f5; border-radius: 20px; padding: 0.6rem 1rem;
        max-width: 86%; width: fit-content; margin-left: auto;
      }
      [data-testid="stChatMessageContent"] { color: #27272a; max-width: 100%; }
      [data-testid="stChatMessageContent"] p,
      [data-testid="stChatMessageContent"] li {
        font-size: 0.93rem; line-height: 1.72;
      }
      [data-testid="stChatMessageContent"] p { margin-bottom: 0.55rem; }
      [data-testid="stChatMessageContent"] ul { margin-top: 0.1rem; }
      [data-testid="stChatMessageContent"] h1 {
        font-size: 1.15rem; font-weight: 600; letter-spacing: -0.02em;
        margin: 0.9rem 0 0.4rem 0;
      }
      [data-testid="stChatMessageContent"] h2 {
        font-size: 1.05rem; font-weight: 600; margin: 0.8rem 0 0.35rem 0;
      }
      [data-testid="stChatMessageContent"] h3 {
        font-size: 0.98rem; font-weight: 600; margin: 0.7rem 0 0.3rem 0;
      }
      [data-testid="stChatMessageContent"] [data-testid="stCaptionContainer"] p {
        font-size: 0.67rem; color: #a1a1aa; margin-top: 0.2rem;
      }
      .cite-row { display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0.35rem 0 0.15rem 0; }
      .cite-chip {
        font-size: 0.66rem; color: #52525b; background: #f8f8f9;
        border: 1px solid #ececee; border-radius: 999px; padding: 0.18rem 0.55rem;
        white-space: nowrap;
      }

      /* --------------------------------------------------------- attachments */
      .attach-row {
        display: flex; flex-wrap: wrap; gap: 0.35rem;
        margin-top: 0.45rem; justify-content: flex-end;
      }
      .attach-chip {
        display: inline-flex; align-items: center; gap: 0.35rem;
        max-width: 280px; font-size: 0.68rem; color: #3f3f46;
        background: #ffffff; border: 1px solid #e4e4e7;
        border-radius: 8px; padding: 0.28rem 0.5rem;
      }
      .attach-name {
        max-width: 170px; white-space: nowrap; overflow: hidden;
        text-overflow: ellipsis; font-weight: 500;
      }
      .attach-size { color: #a1a1aa; font-size: 0.64rem; white-space: nowrap; }
      .composer-scope {
        display: flex; align-items: center; gap: 0.4rem;
        width: fit-content; max-width: 100%;
        margin: 0.2rem auto 0.55rem auto;
        padding: 0.32rem 0.72rem;
        font-size: 0.7rem; color: #52525b;
        background: #f8f8f9; border: 1px solid #ececee; border-radius: 999px;
        white-space: nowrap; overflow: hidden;
      }
      .composer-scope b { color: #27272a; font-weight: 600; white-space: nowrap; }
      .composer-scope .scope-names {
        color: #9ca3af; min-width: 0; flex: 0 1 auto;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }
      .composer-scope .scope-pin { font-size: 0.72rem; }

      [data-testid="stExpander"] {
        border: 1px solid #ececee; border-radius: 11px; background: #fafafa;
        margin-top: 0.4rem;
      }
      [data-testid="stExpander"] summary { font-size: 0.76rem; color: #52525b; }
      [data-testid="stExpander"] summary:hover { color: #18181b; }
      .source-card {
        border: 1px solid #ececee; background: #ffffff; border-radius: 9px;
        padding: 0.55rem 0.7rem; margin: 0.32rem 0;
      }
      .source-head { font-size: 0.74rem; font-weight: 600; color: #27272a; }
      .source-meta { font-size: 0.64rem; color: #9ca3af; margin: 0.1rem 0 0.28rem 0; }
      .source-snippet { font-size: 0.71rem; color: #6b7280; line-height: 1.55; }

      /* --------------------------------------------------------------- welcome */
      .welcome { max-width: 640px; margin: 2rem auto 0; text-align: center; }
      .welcome-mark {
        width: 48px; height: 48px; margin: 0 auto 1rem;
        border-radius: 14px; background: #111827; color: #ffffff;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.1rem; font-weight: 700;
        box-shadow: 0 12px 28px -14px rgba(17, 24, 39, 0.55);
      }
      .welcome h1 {
        font-size: 1.7rem; font-weight: 600; letter-spacing: -0.035em;
        color: #18181b; margin: 0 0 0.5rem 0;
      }
      .welcome p {
        color: #71717a; font-size: 0.92rem; line-height: 1.65;
        margin: 0 auto; max-width: 500px;
      }
      .welcome-steps {
        display: grid; gap: 0.45rem; max-width: 380px; margin: 1.4rem auto 0;
        text-align: left;
      }
      .welcome-step {
        display: flex; align-items: center; gap: 0.65rem;
        border: 1px solid #f0f0f1; background: #fcfcfc; border-radius: 11px;
        padding: 0.6rem 0.8rem; font-size: 0.8rem; color: #52525b;
      }
      .welcome-step b {
        width: 20px; height: 20px; border-radius: 50%; background: #f4f4f5;
        color: #3f3f46; display: flex; align-items: center; justify-content: center;
        font-size: 0.66rem; font-weight: 600; flex: 0 0 20px;
      }
      .st-key-suggestions { max-width: 640px; margin: 0 auto; }
      .st-key-suggestions .stButton > button {
        width: 100%; min-height: 54px; justify-content: flex-start; text-align: left;
        padding: 0.6rem 0.9rem; font-size: 0.81rem; color: #3f3f46;
        border-color: #ececee; box-shadow: 0 1px 2px rgba(9, 9, 11, 0.03);
      }
      .st-key-suggestions .stButton > button:hover {
        background: #fafafa; border-color: #d4d4d8;
        box-shadow: 0 6px 18px -14px rgba(9, 9, 11, 0.35);
      }
      .suggestions-label {
        font-size: 0.68rem; font-weight: 600; color: #a1a1aa;
        text-transform: uppercase; letter-spacing: 0.06em;
        text-align: left; margin: 0 0 0.5rem 0.15rem;
      }
      .block-container:has([data-testid="stChatMessage"]) .welcome,
      .block-container:has([data-testid="stChatMessage"]) .suggestions-label,
      .block-container:has([data-testid="stChatMessage"]) .st-key-suggestions {
        display: none;
      }

      /* ----------------------------------------------------------- chat input */
      [data-testid="stBottom"] { background: #ffffff; }
      [data-testid="stBottom"] > div { background: #ffffff; }
      [data-testid="stBottomBlockContainer"] {
        max-width: 840px; padding: 0 2rem 1.1rem 2rem;
      }
      [data-testid="stChatInput"] {
        border-radius: 18px; border: 1px solid #e4e4e7;
        background: #ffffff; box-shadow: 0 8px 26px -20px rgba(9, 9, 11, 0.45);
      }
      [data-testid="stChatInput"] > div {
        border: none !important; border-radius: 18px; background: transparent;
      }
      [data-testid="stChatInput"]:focus-within {
        border-color: #c9c9ce; box-shadow: 0 10px 30px -20px rgba(9, 9, 11, 0.5);
      }
      [data-testid="stChatInputTextArea"] { font-size: 0.9rem; }
      [data-testid="stChatInputWaveform"], [data-testid="InputInstructions"] { display: none; }

      /* attach button */
      [data-testid="stChatInput"] button[aria-label^="Upload"] {
        width: 30px; height: 30px; border-radius: 9px; color: #52525b !important;
        transition: background 0.12s ease, color 0.12s ease;
      }
      [data-testid="stChatInput"] button[aria-label^="Upload"]:hover {
        background: #f4f4f5; color: #111827 !important;
      }

      /* attachment previews inside the composer */
      [data-testid="stFileChips"] { gap: 0.35rem; }
      [data-testid="stFileChip"] {
        background: #f8f8f9 !important; border: 1px solid #ececee !important;
        border-radius: 9px !important; padding: 0.35rem 0.45rem !important;
        gap: 0.15rem;
      }
      [data-testid="stFileChip"] svg { color: #6b7280; }
      [data-testid="stFileChipName"] {
        font-size: 0.72rem !important; color: #3f3f46 !important;
        font-weight: 500; max-width: 230px;
      }
      [data-testid="stFileChip"] [data-testid="stBaseButton-minimal"] {
        width: 20px; height: 20px; min-height: 0; padding: 2px;
        color: #a1a1aa !important; border-radius: 50%;
      }
      [data-testid="stFileChip"] [data-testid="stBaseButton-minimal"]:hover {
        background: #ececee; color: #52525b !important;
      }
      [data-testid="stFileChip"] [data-testid="stBaseButton-minimal"] svg { color: inherit; }

      /* send button */
      [data-testid="stChatInputSubmitButton"] {
        border-radius: 11px; background: #111827 !important; color: #ffffff !important;
        width: 34px; height: 34px; transition: background 0.12s ease;
      }
      [data-testid="stChatInputSubmitButton"]:hover { background: #000000 !important; }
      [data-testid="stChatInputSubmitButton"]:disabled {
        background: #e4e4e7 !important; color: #a1a1aa !important;
      }
      [data-testid="stChatInputSubmitButton"] svg { fill: currentColor; }

      .stAlert { border-radius: 10px; }
      [data-testid="stAlert"] p { font-size: 0.78rem; }
      hr { border-color: #f1f1f2; }

      /* --------------------------------------------------------------- tools */
      .tool-hero { margin: 0.2rem 0 1rem 0; }
      .tool-hero h1 { font-size: 1.35rem; margin: 0 0 0.25rem 0; color: #111827; letter-spacing: -0.02em; }
      .tool-hero p { color: #6b7280; font-size: 0.82rem; margin: 0; }
      .metric-grid { display: flex; flex-wrap: wrap; gap: 0.55rem; margin: 0.7rem 0 1rem 0; }
      .metric-card {
        flex: 1 1 130px; min-width: 120px; border: 1px solid #ececee;
        border-radius: 11px; padding: 0.65rem 0.75rem; background: #fcfcfd;
      }
      .metric-value { font-size: 1.15rem; font-weight: 700; color: #111827; letter-spacing: -0.02em; }
      .metric-label { font-size: 0.66rem; color: #9ca3af; text-transform: uppercase; letter-spacing: 0.05em; margin-top: 0.15rem; }
      .preview-page {
        white-space: pre-wrap; background: #fcfcfd; border: 1px solid #ececee;
        border-radius: 11px; padding: 0.85rem 0.95rem; font-size: 0.8rem;
        line-height: 1.58; color: #27272a; max-height: 460px; overflow: auto;
      }
      .preview-page mark { background: #fef08a; color: #111827; padding: 0 0.12em; border-radius: 3px; }
      .preview-label { font-size: 0.66rem; font-weight: 600; color: #9ca3af;
        text-transform: uppercase; letter-spacing: 0.06em; margin: 0.8rem 0 0.3rem 0.1rem; }
      .compare-diff { border-left: 3px solid #e4e4e7; padding: 0.15rem 0 0.15rem 0.6rem; margin: 0.35rem 0; font-size: 0.8rem; }
      .compare-doc { font-weight: 600; color: #374151; }

      /* --------------------------------------------------- sidebar components */
      .sb-brand-row { padding: 0.1rem 0.05rem 0.15rem 0.05rem; }
      .sb-brand-row [data-testid="stHorizontalBlock"] { align-items: center; gap: 0.35rem; }
      .sb-brand-row .brand { padding: 0.1rem 0 0.1rem 0.15rem; }

      [data-testid="stSidebar"] [data-testid="stVerticalBlock"][class*="st-key-sb-nav"] { gap: 0.08rem; }
      [data-testid="stSidebar"] [class*="st-key-sb-nav"] { margin-top: 0.2rem; }

      section[data-testid="stSidebar"] [class*="st-key-sb-new-chat"] button {
        justify-content: flex-start; background: #111827; border: 1px solid #111827;
        color: #ffffff; border-radius: 9px; font-weight: 600; font-size: 0.8rem;
        padding: 0.46rem 0.6rem; min-height: 2.15rem;
      }
      section[data-testid="stSidebar"] [class*="st-key-sb-new-chat"] button:hover {
        background: #000000; border-color: #000000; color: #ffffff;
      }
      section[data-testid="stSidebar"] [class*="st-key-sb-new-chat"] button p { margin: 0; }
      [class*="st-key-sb-new-chat"] { margin: 0.45rem 0 0.15rem; }

      [class*="st-key-sidebar_search"] { margin: 0.3rem 0 0.1rem; }
      section[data-testid="stSidebar"] [class*="st-key-sidebar_search"] [data-testid="stTextInputRootElement"] {
        border-radius: 9px; border: 1px solid #e7e7ea; background: #ffffff;
        overflow: hidden; box-shadow: none;
      }
      section[data-testid="stSidebar"] [class*="st-key-sidebar_search"] [data-testid="stTextInputIcon"] { color: #a1a1aa; }
      section[data-testid="stSidebar"] [class*="st-key-sidebar_search"] input {
        font-size: 0.76rem; color: #3f3f46; background: transparent;
      }
      section[data-testid="stSidebar"] [class*="st-key-sidebar_search"] input::placeholder { color: #a1a1aa; }

      .sb-section-head {
        display: flex; align-items: center; justify-content: space-between;
        padding: 0 0.35rem; margin: 0.85rem 0 0.28rem;
      }
      .sb-section-head span:first-child {
        font-size: 0.61rem; font-weight: 600; color: #9ca3af;
        text-transform: uppercase; letter-spacing: 0.07em;
      }
      .sb-count { font-size: 0.59rem; color: #b6b6bd; }
      .sb-empty { font-size: 0.7rem; color: #a1a1aa; padding: 0.35rem 0.45rem; line-height: 1.5; }
      .sb-group { padding: 0.42rem 0.45rem 0.12rem; font-size: 0.6rem; font-weight: 600; color: #b0b0b8; letter-spacing: 0.03em; }

      section[data-testid="stSidebar"] [class*="st-key-sbnav-"] button {
        border: none; background: transparent; box-shadow: none;
        justify-content: flex-start; text-align: left;
        padding: 0.3rem 0.5rem; border-radius: 8px; font-size: 0.78rem;
        font-weight: 500; color: #3f3f46; min-height: 1.8rem;
      }
      section[data-testid="stSidebar"] [class*="st-key-sbnav-"] button:hover { background: #f0f0f3; color: #111827; }
      section[data-testid="stSidebar"] [class*="st-key-sbnav-"] button[kind="primary"] {
        background: #ececef; border: none; color: #111827; font-weight: 600;
      }
      section[data-testid="stSidebar"] [class*="st-key-sbnav-"] button p { margin: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
      section[data-testid="stSidebar"] [class*="st-key-sbnav-"] button > div,
      section[data-testid="stSidebar"] [class*="st-key-sb-new-chat"] button > div,
      section[data-testid="stSidebar"] [class*="st-key-sb-theme"] button > div,
      section[data-testid="stSidebar"] [class*="st-key-sb-settings"] button > div,
      section[data-testid="stSidebar"] [class*="st-key-sb-help"] button > div,
      section[data-testid="stSidebar"] [class*="st-key-sbhist-"] button > div,
      section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button > div {
        justify-content: flex-start; width: 100%;
      }

      section[data-testid="stSidebar"] [class*="st-key-sbhist-"] button {
        border: none; background: transparent; box-shadow: none;
        justify-content: flex-start; text-align: left;
        padding: 0.34rem 0.45rem; border-radius: 7px; font-size: 0.76rem;
        color: #3f3f46; min-height: 1.85rem;
      }
      section[data-testid="stSidebar"] [class*="st-key-sbhist-"] button:hover { background: #f0f0f3; color: #111827; }
      section[data-testid="stSidebar"] [class*="st-key-sbhist-"] button p {
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin: 0;
      }
      section[data-testid="stSidebar"] [class*="st-key-sbhist-"] button[kind="primary"] {
        background: #ececef; color: #111827; font-weight: 600;
      }
      [data-testid="stMain"] [class*="st-key-pghist-"] button {
        border: none; background: transparent; box-shadow: none;
        justify-content: flex-start; text-align: left;
        padding: 0.42rem 0.55rem; border-radius: 8px; font-size: 0.8rem;
        color: #3f3f46; min-height: 2rem;
      }
      [data-testid="stMain"] [class*="st-key-pghist-"] button:hover { background: #f0f0f3; }
      [data-testid="stMain"] [class*="st-key-pghist-"] button p {
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis; margin: 0;
      }
      [data-testid="stMain"] [class*="st-key-pghist-"] button[kind="primary"] {
        background: #ececef; color: #111827; font-weight: 600;
      }
      section[data-testid="stSidebar"] [class*="st-key-sbmenu-"] button {
        border: none; background: transparent; box-shadow: none;
        width: 24px; min-height: 24px; height: 24px; padding: 0;
        border-radius: 6px; color: #a1a1aa; font-size: 0.8rem; margin-left: auto;
      }
      section[data-testid="stSidebar"] [class*="st-key-sbmenu-"] button:hover { background: #e9e9ec; color: #52525b; }
      section[data-testid="stSidebar"] [class*="st-key-sbmenu-"] button p { margin: 0; line-height: 1; }

      .st-key-sb-history-list { max-height: 33vh; overflow-y: auto; padding-right: 2px; }
      .st-key-sb-history-list::-webkit-scrollbar { width: 6px; }
      .st-key-sb-history-list::-webkit-scrollbar-thumb { background: #e0e0e5; border-radius: 999px; }
      .st-key-sb-doc-list { max-height: 27vh; overflow-y: auto; padding-right: 2px; }
      .st-key-sb-doc-list::-webkit-scrollbar { width: 6px; }
      .st-key-sb-doc-list::-webkit-scrollbar-thumb { background: #e0e0e5; border-radius: 999px; }

      [data-testid="stSidebar"] hr { margin: 0.55rem 0; border-color: #f0f0f2; }

      section[data-testid="stSidebar"] [class*="st-key-sb-theme"] button,
      section[data-testid="stSidebar"] [class*="st-key-sb-settings"] button,
      section[data-testid="stSidebar"] [class*="st-key-sb-help"] button {
        border: none; background: transparent; box-shadow: none;
        justify-content: flex-start; padding: 0.38rem 0.52rem; border-radius: 8px;
        font-size: 0.77rem; color: #3f3f46; min-height: 1.95rem;
      }
      section[data-testid="stSidebar"] [class*="st-key-sb-theme"] button:hover,
      section[data-testid="stSidebar"] [class*="st-key-sb-settings"] button:hover,
      section[data-testid="stSidebar"] [class*="st-key-sb-help"] button:hover { background: #f0f0f3; color: #111827; }
      section[data-testid="stSidebar"] [class*="st-key-sb-theme"] button p,
      section[data-testid="stSidebar"] [class*="st-key-sb-settings"] button p,
      section[data-testid="stSidebar"] [class*="st-key-sb-help"] button p { margin: 0; }
      section[data-testid="stSidebar"] [class*="st-key-sb-settings"] { margin-top: 0.15rem; }
      section[data-testid="stSidebar"] [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"].st-key-sb-bottom) {
        position: sticky; bottom: 0; z-index: 6;
        background: #fbfbfc; padding-top: 0.3rem;
      }
      section[data-testid="stSidebar"] .st-key-sb-bottom {
        gap: 0.32rem; background: #fbfbfc; padding: 0.15rem 0 0.2rem;
        border-top: 1px solid #ececee;
      }
      section[data-testid="stSidebar"] .st-key-sb-utils [data-testid="stHorizontalBlock"] { gap: 0.3rem; }
      section[data-testid="stSidebar"] .st-key-sb-utils [data-testid="stColumn"] { flex: 1 1 0; min-width: 0; }
      section[data-testid="stSidebar"] .st-key-sb-utils button {
        justify-content: center; padding: 0.34rem 0; min-height: 1.8rem; width: 100%;
      }
      section[data-testid="stSidebar"] .st-key-sb-utils button::before { margin-right: 0; }
      section[data-testid="stSidebar"] .st-key-sb-utils button p {
        position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
        overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
      }
      section[data-testid="stSidebar"] .st-key-sb-utils [data-testid="stPopoverButton"] > div > div:first-child {
        justify-content: center; width: auto;
      }
      section[data-testid="stSidebar"] .st-key-sb-utils [data-testid="stPopoverButton"] > div > div:first-child > span {
        justify-content: center;
      }
      section[data-testid="stSidebar"] [class*="st-key-sb-settings"] [data-testid="stPopoverButton"] > div > div:first-child,
      section[data-testid="stSidebar"] [class*="st-key-sb-help"] [data-testid="stPopoverButton"] > div > div:first-child,
      section[data-testid="stSidebar"] [class*="st-key-sb-profile"] [data-testid="stPopoverButton"] > div > div:first-child {
        justify-content: flex-start; width: 100%;
      }
      section[data-testid="stSidebar"] [data-testid="stPopoverButton"] > div > div:last-child {
        display: none;
      }
      section[data-testid="stSidebar"] [class*="st-key-sb-settings"] button svg,
      section[data-testid="stSidebar"] [class*="st-key-sb-help"] button svg,
      section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button svg,
      section[data-testid="stSidebar"] [class*="st-key-sb-settings"] button [data-testid="stIconMaterial"],
      section[data-testid="stSidebar"] [class*="st-key-sb-help"] button [data-testid="stIconMaterial"],
      section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button [data-testid="stIconMaterial"] {
        display: none;
      }

      [class*="st-key-sb-profile"] { margin-top: 0; }
      section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button {
        border: 1px solid #e9e9ec; background: #ffffff; box-shadow: none;
        justify-content: flex-start; padding: 0.4rem 0.5rem; border-radius: 10px;
        font-size: 0.76rem; font-weight: 600; color: #27272a; min-height: 2.25rem;
      }
      section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button:hover { background: #f7f7f9; border-color: #dedee3; }
      section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button p { margin: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }

      section[data-testid="stSidebar"] [class*="st-key-sb-collapse"] button {
        border: none; background: transparent; box-shadow: none;
        color: #8b8b93; height: 28px; min-height: 28px; padding: 0.12rem;
        border-radius: 7px; display: flex; align-items: center; justify-content: center;
      }
      section[data-testid="stSidebar"] [class*="st-key-sb-collapse"] button:hover { background: #f0f0f3; color: #27272a; }
      section[data-testid="stSidebar"] [class*="st-key-sb-collapse"] button p { display: none; }

      .sb-avatar-initial {
        width: 26px; height: 26px; border-radius: 50%; background: #111827;
        color: #ffffff; display: inline-flex; align-items: center; justify-content: center;
        font-size: 0.66rem; font-weight: 700; flex: 0 0 26px; margin-right: 7px;
      }

      /* compact (icon-only) mode */
      section[data-testid="stSidebar"]:has(.dm-compact-marker) {
        width: 74px !important; min-width: 74px !important; max-width: 74px !important;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [data-testid="stSidebarUserContent"] {
        width: 54px !important;
        padding: 0.6rem 0.42rem 0.7rem 0.42rem;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .sb-hide-compact { display: none !important; }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sbnav-"] button,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-new-chat"] button,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-theme"] button,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-settings"] button,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-help"] button,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-profile"] button {
        justify-content: center; padding: 0.42rem 0; width: 100%;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sbnav-"] button p,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-new-chat"] button p,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-theme"] button p,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-settings"] button p,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-help"] button p,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-profile"] button p {
        position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
        overflow: hidden; clip: rect(0, 0, 0, 0); white-space: nowrap; border: 0;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sbnav-"] button > div,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-new-chat"] button > div,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-theme"] button > div,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-settings"] button > div,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-help"] button > div,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-profile"] button > div {
        justify-content: center; width: auto;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sbnav-"] button::before,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-new-chat"] button::before,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-theme"] button::before,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-settings"] button::before,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-help"] button::before,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-profile"] button::before {
        margin-right: 0;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .sb-brand-row { padding: 0; }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-brand-row"] [data-testid="stHorizontalBlock"] {
        flex-direction: column; gap: 0.18rem; width: 100%;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-brand-row"] [data-testid="stColumn"] {
        width: 100% !important; flex: 1 1 auto !important; min-width: 0 !important;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .brand { justify-content: center; gap: 0; }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-brand-row"] [data-testid="stMarkdown"],
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-brand-row"] .stMarkdown {
        height: 30px; min-height: 30px;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-collapse"] button {
        width: 28px; height: 20px; min-height: 20px; margin: 0 auto;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [data-testid="stSidebarUserContent"] > div > [data-testid="stVerticalBlock"] {
        gap: 0.18rem;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sbnav-"] button {
        min-height: 1.65rem; padding: 0.28rem 0;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-settings"] button,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-help"] button,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-theme"] button,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-profile"] button {
        min-height: 1.7rem; padding: 0.28rem 0;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sb-bottom {
        padding-top: 0.1rem;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sb-utils [data-testid="stHorizontalBlock"] {
        flex-direction: column; gap: 0.16rem;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sb-utils [data-testid="stColumn"] {
        width: 100% !important; flex: 1 1 auto !important; min-width: 0 !important;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sb-utils button {
        min-height: 1.65rem; padding: 0.26rem 0;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-collapse"] button {
        width: 28px; margin: 0 auto;
      }

      @media (max-width: 640px) {
        section[data-testid="stSidebar"] {
          width: min(86vw, 320px) !important; min-width: min(86vw, 320px) !important;
          max-width: min(86vw, 320px) !important;
        }
        section[data-testid="stSidebar"]:has(.dm-compact-marker) {
          width: 74px !important; min-width: 74px !important; max-width: 74px !important;
        }
        [data-testid="stSidebarUserContent"] {
          width: min(calc(86vw - 20px), 300px) !important;
        }
        section[data-testid="stSidebar"]:has(.dm-compact-marker) [data-testid="stSidebarUserContent"] {
          width: 54px !important;
        }
      }

      /* --------------------------------------------------------- app pages */
      .page-head { max-width: 840px; margin: 0.2rem 0 1.1rem; }
      .page-head h1 {
        font-size: 1.32rem; font-weight: 650; letter-spacing: -0.025em;
        color: #18181b; margin: 0 0 0.3rem;
      }
      .page-head p { color: #71717a; font-size: 0.84rem; line-height: 1.6; margin: 0; }
      .page-empty {
        border: 1px dashed #e4e4e7; border-radius: 12px; padding: 1.4rem;
        text-align: center; color: #71717a; font-size: 0.84rem; background: #fcfcfd;
      }
      .page-note { font-size: 0.72rem; color: #9ca3af; line-height: 1.55; margin-top: 0.5rem; }
      .stat-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
        gap: 0.6rem; margin: 0.9rem 0 1.2rem;
      }
      .stat-card {
        border: 1px solid #ececee; border-radius: 11px; background: #fcfcfd;
        padding: 0.8rem 0.9rem;
      }
      .stat-value { font-size: 1.25rem; font-weight: 650; letter-spacing: -0.03em; color: #18181b; }
      .stat-label { font-size: 0.68rem; color: #9ca3af; margin-top: 0.15rem; }
      .page-row {
        display: flex; align-items: center; justify-content: space-between; gap: 0.8rem;
        border: 1px solid #ececee; background: #ffffff; border-radius: 10px;
        padding: 0.55rem 0.75rem; margin: 0.35rem 0;
      }
      .page-row-main { min-width: 0; }
      .page-row-title {
        font-size: 0.8rem; font-weight: 550; color: #27272a;
        white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
      }
      .page-row-meta { font-size: 0.67rem; color: #9ca3af; margin-top: 0.1rem; }
      .page-badge {
        font-size: 0.62rem; border-radius: 999px; padding: 0.16rem 0.5rem;
        background: #f4f4f5; color: #52525b; white-space: nowrap;
      }
      .page-group-label {
        font-size: 0.64rem; font-weight: 600; color: #b0b0b8; letter-spacing: 0.04em;
        text-transform: uppercase; margin: 1rem 0 0.25rem;
      }
      .sb-supported { font-size: 0.62rem; color: #a1a1aa; padding: 0.15rem 0.45rem 0.35rem; line-height: 1.55; }
      .sb-supported b { color: #71717a; font-weight: 600; }

      /* profile avatar */
      section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button::before {
        content: "G"; width: 24px; height: 24px; border-radius: 50%;
        background: #111827; color: #ffffff; display: inline-flex;
        align-items: center; justify-content: center; font-size: 0.6rem;
        font-weight: 700; margin-right: 8px; flex: 0 0 24px;
      }
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-profile"] button::before {
        margin-right: 0;
      }

      /* hide dense sections when collapsed to icons */
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sidebar_search,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sb-history-section,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sb-docs-section,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sb-tools-section,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .st-key-sb-conn,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .side-label,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .sb-section-head,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .sb-empty,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .sb-group,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .sb-supported,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) .sb-foot,
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sbhist-"],
      section[data-testid="stSidebar"]:has(.dm-compact-marker) [class*="st-key-sb-doc-list"],
      section[data-testid="stSidebar"]:has(.dm-compact-marker) hr {
        display: none !important;
      }

      /* ------------------------------------------------------------ dark mode */
      body:has(.dm-dark-marker) {
        background: #0e0f13;
        color: #e4e4e7;
        --background-color: #0e0f13;
        --secondary-background-color: #17191f;
        --text-color: #e4e4e7;
        --primary-color: #f4f4f5;
      }
      body:has(.dm-dark-marker) [data-testid="stAppViewContainer"],
      body:has(.dm-dark-marker) [data-testid="stMain"],
      body:has(.dm-dark-marker) [data-testid="stMainBlockContainer"] {
        background: #0e0f13; color: #e4e4e7;
      }
      body:has(.dm-dark-marker) [data-testid="stHeader"] { background: transparent; }
      body:has(.dm-dark-marker) [data-testid="stSidebar"],
      body:has(.dm-dark-marker) [data-testid="stSidebarContent"] {
        background: #14161b; border-right-color: #24262d;
      }
      body:has(.dm-dark-marker) [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"].st-key-sb-bottom),
      body:has(.dm-dark-marker) .st-key-sb-bottom {
        background: #14161b; border-top-color: #24262d;
      }
      body:has(.dm-dark-marker) .brand-mark { background: #f4f4f5; color: #111827; }
      body:has(.dm-dark-marker) .brand-name { color: #f4f4f5; }
      body:has(.dm-dark-marker) .brand-sub,
      body:has(.dm-dark-marker) .conn { color: #8b8d98; }
      body:has(.dm-dark-marker) .side-label,
      body:has(.dm-dark-marker) .sb-section-head span:first-child,
      body:has(.dm-dark-marker) .sb-empty,
      body:has(.dm-dark-marker) .sb-supported,
      body:has(.dm-dark-marker) .sb-foot { color: #838691; }
      body:has(.dm-dark-marker) .sb-group { color: #6f727c; }
      body:has(.dm-dark-marker) .sb-count { color: #6f727c; }

      body:has(.dm-dark-marker) div.stButton > button,
      body:has(.dm-dark-marker) div.stPopover > button {
        background: #17191f; border-color: #2a2d35; color: #d4d4d8;
      }
      body:has(.dm-dark-marker) div.stButton > button:hover,
      body:has(.dm-dark-marker) div.stPopover > button:hover {
        background: #1f222a; border-color: #3a3e48; color: #f4f4f5;
      }
      body:has(.dm-dark-marker) div.stButton > button[kind="primary"] {
        background: #f4f4f5; border-color: #f4f4f5; color: #111827;
      }
      body:has(.dm-dark-marker) div.stButton > button[kind="primary"]:hover {
        background: #ffffff; border-color: #ffffff; color: #000000;
      }
      body:has(.dm-dark-marker) div.stButton > button:focus:not(:active) {
        border-color: #4b505c; color: #f4f4f5;
      }

      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-new-chat"] button {
        background: #f4f4f5; border-color: #f4f4f5; color: #111827;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-new-chat"] button:hover {
        background: #ffffff; border-color: #ffffff;
      }
      body:has(.dm-dark-marker) [class*="st-key-sb-nav-"] button,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sbnav-"] button,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sbhist-"] button,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-theme"] button,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-settings"] button,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-help"] button {
        background: transparent; border: none; color: #c7c9d1;
      }
      body:has(.dm-dark-marker) [class*="st-key-sb-nav-"] button:hover,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sbnav-"] button:hover,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sbhist-"] button:hover,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-theme"] button:hover,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-settings"] button:hover,
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-help"] button:hover {
        background: #1f222a; color: #f4f4f5;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sbnav-"] button[kind="primary"],
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sbhist-"] button[kind="primary"],
      body:has(.dm-dark-marker) [data-testid="stMain"] [class*="st-key-pghist-"] button[kind="primary"] {
        background: #262a33; color: #f4f4f5;
      }
      body:has(.dm-dark-marker) [data-testid="stMain"] [class*="st-key-pghist-"] button {
        background: transparent; color: #c7c9d1;
      }
      body:has(.dm-dark-marker) [data-testid="stMain"] [class*="st-key-pghist-"] button:hover {
        background: #1f222a; color: #f4f4f5;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button {
        background: #17191f; border-color: #2a2d35; color: #e4e4e7;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button:hover {
        background: #1f222a; border-color: #3a3e48;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-profile"] button::before {
        background: #f4f4f5; color: #111827;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sbmenu-"] button { color: #838691; }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sbmenu-"] button:hover {
        background: #262a33; color: #d4d4d8;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-collapse"] button { color: #838691; }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sb-collapse"] button:hover {
        background: #1f222a; color: #e4e4e7;
      }

      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sidebar_search"] [data-testid="stTextInputRootElement"] {
        background: #17191f; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sidebar_search"] [data-testid="stTextInputIcon"] { color: #7f838e; }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sidebar_search"] input {
        color: #e4e4e7; background: transparent;
      }
      body:has(.dm-dark-marker) section[data-testid="stSidebar"] [class*="st-key-sidebar_search"] input::placeholder { color: #6f727c; }

      body:has(.dm-dark-marker) .doc-row:hover { background: #1f222a; }
      body:has(.dm-dark-marker) .doc-name { color: #e4e4e7; }
      body:has(.dm-dark-marker) .doc-meta { color: #838691; }
      body:has(.dm-dark-marker) .doc-icon { color: #9ca3af; }
      body:has(.dm-dark-marker) .doc-warn { color: #fbbf24; }

      body:has(.dm-dark-marker) [data-testid="stExpander"] {
        background: #14161b; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) [data-testid="stExpander"] details {
        background: #17191f; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) [data-testid="stExpander"] summary { color: #b4b6bf; }
      body:has(.dm-dark-marker) [data-testid="stExpander"] summary:hover,
      body:has(.dm-dark-marker) [data-testid="stExpander"] summary:focus {
        background: #1f222a; color: #f4f4f5;
      }
      body:has(.dm-dark-marker) [data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
        background: #17191f; border-color: #3a3e48;
      }
      body:has(.dm-dark-marker) [data-testid="stFileUploaderDropzoneInstructions"] span,
      body:has(.dm-dark-marker) [data-testid="stFileUploaderDropzoneInstructions"] small,
      body:has(.dm-dark-marker) [data-testid="stFileUploaderDropzone"] span {
        color: #9ea1ab;
      }

      body:has(.dm-dark-marker) [data-testid="stChatMessageContent"] { color: #e4e4e7; }
      body:has(.dm-dark-marker) [data-testid="stChatMessageContent"] p,
      body:has(.dm-dark-marker) [data-testid="stChatMessageContent"] li { color: #e4e4e7; }
      body:has(.dm-dark-marker) [data-testid="stChatMessage"] > div[aria-hidden="true"] {
        background: #f4f4f5; color: #111827;
      }
      body:has(.dm-dark-marker) [data-testid="stChatMessage"]:has([data-testid="stChatMessageContent"][aria-label="Chat message from user"]) [data-testid="stChatMessageContent"] {
        background: #24262d;
      }
      body:has(.dm-dark-marker) [data-testid="stChatMessageContent"] [data-testid="stCaptionContainer"] p {
        color: #838691;
      }
      body:has(.dm-dark-marker) .cite-chip {
        background: #1d2027; border-color: #2a2d35; color: #a1a3ad;
      }
      body:has(.dm-dark-marker) .attach-chip {
        background: #17191f; border-color: #2a2d35; color: #d4d4d8;
      }
      body:has(.dm-dark-marker) .attach-size { color: #838691; }
      body:has(.dm-dark-marker) .composer-scope {
        background: #1d2027; border-color: #2a2d35; color: #a1a3ad;
      }
      body:has(.dm-dark-marker) .composer-scope b { color: #f4f4f5; }
      body:has(.dm-dark-marker) .composer-scope .scope-names { color: #838691; }

      body:has(.dm-dark-marker) [data-testid="stBottom"],
      body:has(.dm-dark-marker) [data-testid="stBottom"] > div { background: #0e0f13; }
      body:has(.dm-dark-marker) [data-testid="stChatInput"] {
        background: #17191f; border-color: #2a2d35;
        box-shadow: 0 8px 26px -18px rgba(0, 0, 0, 0.9);
      }
      body:has(.dm-dark-marker) [data-testid="stChatInput"]:focus-within {
        border-color: #4b505c;
      }
      body:has(.dm-dark-marker) [data-testid="stChatInputTextArea"] { color: #e4e4e7; }
      body:has(.dm-dark-marker) [data-testid="stChatInputTextArea"]::placeholder { color: #6f727c; }
      body:has(.dm-dark-marker) [data-testid="stFileChip"] {
        background: #1d2027 !important; border-color: #2a2d35 !important;
      }
      body:has(.dm-dark-marker) [data-testid="stFileChipName"] { color: #d4d4d8 !important; }
      body:has(.dm-dark-marker) [data-testid="stFileChip"] svg { color: #9ca3af; }
      body:has(.dm-dark-marker) [data-testid="stChatInput"] button[aria-label^="Upload"] {
        color: #b4b6bf !important;
      }
      body:has(.dm-dark-marker) [data-testid="stChatInput"] button[aria-label^="Upload"]:hover {
        background: #24262d; color: #f4f4f5 !important;
      }
      body:has(.dm-dark-marker) [data-testid="stChatInputSubmitButton"] {
        background: #f4f4f5 !important; color: #111827 !important;
      }
      body:has(.dm-dark-marker) [data-testid="stChatInputSubmitButton"]:hover {
        background: #ffffff !important;
      }
      body:has(.dm-dark-marker) [data-testid="stChatInputSubmitButton"]:disabled {
        background: #2a2d35 !important; color: #6f727c !important;
      }

      body:has(.dm-dark-marker) .source-card {
        background: #17191f; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) .source-head { color: #e4e4e7; }
      body:has(.dm-dark-marker) .source-meta { color: #838691; }
      body:has(.dm-dark-marker) .source-snippet { color: #a1a3ad; }

      body:has(.dm-dark-marker) .welcome h1 { color: #f4f4f5; }
      body:has(.dm-dark-marker) .welcome p { color: #a1a3ad; }
      body:has(.dm-dark-marker) .welcome-mark { background: #f4f4f5; color: #111827; box-shadow: none; }
      body:has(.dm-dark-marker) .welcome-step {
        background: #17191f; border-color: #2a2d35; color: #b4b6bf;
      }
      body:has(.dm-dark-marker) .welcome-step b { background: #262a33; color: #e4e4e7; }
      body:has(.dm-dark-marker) .st-key-suggestions .stButton > button {
        background: #17191f; border-color: #2a2d35; color: #d4d4d8;
        box-shadow: none;
      }
      body:has(.dm-dark-marker) .st-key-suggestions .stButton > button:hover {
        background: #1f222a; border-color: #3a3e48;
      }
      body:has(.dm-dark-marker) .suggestions-label { color: #6f727c; }

      body:has(.dm-dark-marker) .tool-hero h1 { color: #f4f4f5; }
      body:has(.dm-dark-marker) .tool-hero p { color: #9ea1ab; }
      body:has(.dm-dark-marker) .metric-card {
        background: #17191f; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) .metric-value { color: #f4f4f5; }
      body:has(.dm-dark-marker) .metric-label { color: #838691; }
      body:has(.dm-dark-marker) .preview-page {
        background: #17191f; border-color: #2a2d35; color: #d4d4d8;
      }
      body:has(.dm-dark-marker) .preview-page mark { background: #854d0e; color: #fef9c3; }
      body:has(.dm-dark-marker) .preview-label { color: #838691; }
      body:has(.dm-dark-marker) .compare-diff { border-left-color: #2a2d35; }
      body:has(.dm-dark-marker) .compare-doc { color: #d4d4d8; }

      body:has(.dm-dark-marker) .page-head h1 { color: #f4f4f5; }
      body:has(.dm-dark-marker) .page-head p { color: #9ea1ab; }
      body:has(.dm-dark-marker) .page-empty {
        background: #14161b; border-color: #2a2d35; color: #9ea1ab;
      }
      body:has(.dm-dark-marker) .page-note { color: #838691; }
      body:has(.dm-dark-marker) .stat-card {
        background: #17191f; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) .stat-value { color: #f4f4f5; }
      body:has(.dm-dark-marker) .stat-label { color: #838691; }
      body:has(.dm-dark-marker) .page-row {
        background: #17191f; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) .page-row-title { color: #e4e4e7; }
      body:has(.dm-dark-marker) .page-row-meta { color: #838691; }
      body:has(.dm-dark-marker) .page-badge { background: #262a33; color: #b4b6bf; }
      body:has(.dm-dark-marker) .page-group-label { color: #6f727c; }
      body:has(.dm-dark-marker) .sb-supported b { color: #9ea1ab; }

      body:has(.dm-dark-marker) [data-baseweb="input"],
      body:has(.dm-dark-marker) [data-baseweb="select"] > div,
      body:has(.dm-dark-marker) [data-baseweb="textarea"],
      body:has(.dm-dark-marker) [data-testid="stTextInput"] input,
      body:has(.dm-dark-marker) [data-testid="stNumberInput"] input {
        background: #17191f; color: #e4e4e7; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) [data-baseweb="menu"],
      body:has(.dm-dark-marker) [data-baseweb="popover"] > div,
      body:has(.dm-dark-marker) [data-testid="stPopoverBody"] {
        background: #17191f; color: #e4e4e7; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) [data-baseweb="menu"] li { color: #d4d4d8; }
      body:has(.dm-dark-marker) [data-baseweb="menu"] li:hover { background: #24262d; }
      body:has(.dm-dark-marker) [role="listbox"] { background: #17191f; }
      body:has(.dm-dark-marker) [role="option"] { color: #d4d4d8; }
      body:has(.dm-dark-marker) [role="option"]:hover { background: #24262d; }

      body:has(.dm-dark-marker) [data-testid="stAlert"] {
        background: #17191f; border: 1px solid #2a2d35; color: #e4e4e7;
      }
      body:has(.dm-dark-marker) [data-testid="stToast"] {
        background: #1f222a; color: #e4e4e7; border: 1px solid #2a2d35;
      }
      body:has(.dm-dark-marker) [data-testid="stTooltipContent"] {
        background: #262a33; color: #f4f4f5;
      }
      body:has(.dm-dark-marker) [data-testid="stMetric"] {
        background: #17191f; border-color: #2a2d35;
      }
      body:has(.dm-dark-marker) hr,
      body:has(.dm-dark-marker) [data-testid="stSidebar"] hr { border-color: #24262d; }
      body:has(.dm-dark-marker) a { color: #c7c9d1; }
      body:has(.dm-dark-marker) ::-webkit-scrollbar-thumb { background: #343842; }
      body:has(.dm-dark-marker) .st-key-sb-history-list::-webkit-scrollbar-thumb,
      body:has(.dm-dark-marker) .st-key-sb-doc-list::-webkit-scrollbar-thumb {
        background: #343842;
      }

      @media (max-width: 900px) {
        .block-container { padding: 0.8rem 1rem 1.5rem 1rem; }
        [data-testid="stBottomBlockContainer"] { padding: 0 1rem 0.8rem 1rem; }
        .welcome h1 { font-size: 1.5rem; }
        .welcome { margin-top: 3vh; }
      }
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------- helpers
def page_text(source: dict[str, Any]) -> str:
    start = source.get("page_number")
    end = source.get("page_end")
    if not start:
        return "page unknown"
    if end and end != start:
        return f"pages {start}–{end}"
    return f"page {start}"


def strip_citation_footer(answer: str, sources: list[dict[str, Any]] | None) -> str:
    """Hide inline citation footers when structured source chips exist."""
    if not sources:
        return answer
    return re.sub(
        r"\n{2,}\s*\*{0,3}Sources?\*{0,3}:\s.*$",
        "",
        answer.strip(),
        flags=re.DOTALL,
    ).strip()


def attachment_size(uploaded: Any) -> int:
    """Size of a Streamlit UploadedFile in bytes."""
    try:
        return len(uploaded.getvalue())
    except Exception:  # pragma: no cover - defensive for unusual upload objects
        return int(getattr(uploaded, "size", 0) or 0)


def human_size(size: int) -> str:
    if size >= 1024 * 1024:
        return f"{size / (1024 * 1024):.1f} MB"
    if size >= 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size} B"


def attachment_icon(filename: str) -> str:
    extension = os.path.splitext(filename)[1].lower()
    return {
        ".pdf": "📕",
        ".docx": "📘",
        ".csv": "📊",
    }.get(extension, "📄")


def validate_attachments(
    files: list[Any], max_mb: int, max_files: int
) -> tuple[list[Any], list[str]]:
    """Filter attachments and return user-facing error messages."""
    if len(files) > max_files:
        return [], [f"You can attach up to {max_files} files per message."]

    valid: list[Any] = []
    errors: list[str] = []
    seen: set[tuple[str, int]] = set()
    for uploaded in files:
        name = str(getattr(uploaded, "name", "file"))
        size = attachment_size(uploaded)
        extension = os.path.splitext(name)[1].lower()
        if extension not in {".pdf", ".txt", ".docx", ".csv"}:
            errors.append(
                f"{name}: only PDF, DOCX, TXT, and CSV files are supported."
            )
        elif size == 0:
            errors.append(f"{name}: the file is empty.")
        elif size > max_mb * 1024 * 1024:
            errors.append(
                f"{name}: {human_size(size)} exceeds the {max_mb} MB limit."
            )
        elif (name.lower(), size) in seen:
            errors.append(f"{name}: duplicate attachment skipped.")
        else:
            seen.add((name.lower(), size))
            valid.append(uploaded)
    return valid, errors


def remember_chat_documents(documents: list[dict[str, str]]) -> None:
    """Persist document scope for follow-up questions in this conversation."""
    ids: list[str] = st.session_state.chat_doc_ids
    names: dict[str, str] = st.session_state.chat_doc_names
    for document in documents:
        document_id = document["id"]
        if document_id not in ids:
            ids.append(document_id)
        names[document_id] = document["name"]
    st.session_state.chat_doc_ids = ids
    st.session_state.chat_doc_names = names
    persist_chat_scope()


def upload_attachments(
    files: list[Any],
) -> tuple[list[dict[str, str]], list[str]]:
    """Upload files and return indexed documents plus per-file errors."""
    report = upload_documents(files)
    indexed: list[dict[str, str]] = []
    errors: list[str] = []
    for item in report.get("results", []):
        status = item.get("status")
        filename = str(item.get("filename", "file"))
        message = str(item.get("message", ""))
        document = item.get("document") or {}
        document_id = document.get("id") or item.get("existing_document_id")
        if status in {"created", "duplicate"} and document_id:
            indexed.append(
                {
                    "id": str(document_id),
                    "name": str(document.get("original_filename") or filename),
                }
            )
        else:
            errors.append(f"{filename}: {message or 'processing failed'}")
    return indexed, errors


def render_attachments(attachments: list[dict[str, Any]]) -> None:
    if not attachments:
        return
    chips: list[str] = []
    for attachment in attachments:
        name = str(attachment.get("name", "file"))
        chips.append(
            f'<span class="attach-chip">{attachment_icon(name)} '
            f'<span class="attach-name">{html.escape(name)}</span>'
            f'<span class="attach-size">{human_size(int(attachment.get("size") or 0))}</span>'
            "</span>"
        )
    st.markdown(
        f'<div class="attach-row">{"".join(chips)}</div>',
        unsafe_allow_html=True,
    )


def render_chat_scope() -> None:
    """Show which attached documents the conversation is scoped to."""
    document_ids: list[str] = st.session_state.get("chat_doc_ids") or []
    if not document_ids:
        return
    names = [
        st.session_state.chat_doc_names.get(document_id, "document")
        for document_id in document_ids
    ]
    preview = ", ".join(names[:2])
    if len(names) > 2:
        preview += f" +{len(names) - 2} more"
    st.markdown(
        f'<div class="composer-scope"><span class="scope-pin">📎</span> '
        f'Answering from <b>{len(document_ids)} attached document'
        f'{"s" if len(document_ids) != 1 else ""}</b>'
        f'<span class="scope-names">· {html.escape(preview)}</span></div>',
        unsafe_allow_html=True,
    )


def render_sources(sources: list[dict[str, Any]], *, expanded: bool = False) -> None:
    if not sources:
        return

    chips: list[str] = []
    seen: set[tuple[str, str]] = set()
    for source in sources:
        filename = str(source.get("filename", "Unknown"))
        page = page_text(source)
        key = (filename, page)
        if key in seen:
            continue
        seen.add(key)
        chips.append(
            f'<span class="cite-chip">📄 {html.escape(filename)} · {page}</span>'
        )
        if len(chips) == 4:
            break
    if chips:
        st.markdown(
            f'<div class="cite-row">{"".join(chips)}</div>',
            unsafe_allow_html=True,
        )

    with st.expander(f"View source passages · {len(sources)}", expanded=expanded):
        for source in sources:
            filename = html.escape(str(source.get("filename", "Unknown")))
            snippet = html.escape(str(source.get("snippet", "")))
            label = html.escape(str(source.get("label", "S1")))
            score = float(source.get("similarity") or 0.0)
            st.markdown(
                f"""
                <div class="source-card">
                  <div class="source-head">[{label}] {filename}</div>
                  <div class="source-meta">{page_text(source)} · similarity {score:.1%}</div>
                  <div class="source-snippet">{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            document_id = str(source.get("document_id") or "")
            if document_id:
                preview_col, download_col = st.columns(2, gap="small")
                if preview_col.button(
                    "Preview page",
                    key=f"preview-src-{id(source)}",
                    use_container_width=True,
                ):
                    st.session_state.preview_doc_id = document_id
                    st.session_state.preview_request = {
                        "page": source.get("page_number"),
                        "highlight": str(source.get("snippet") or "")[:180],
                    }
                    st.session_state.preview_result = None
                    st.session_state.tool_mode = "preview"
                    st.rerun()
                download_col.link_button(
                    "Download original",
                    document_download_url(document_id),
                    key=f"download-src-{id(source)}",
                    use_container_width=True,
                )


def render_retrieval(retrieval: list[dict[str, Any]] | None) -> None:
    if not retrieval:
        return
    with st.expander(f"🔬 Retrieval debug · {len(retrieval)} chunk(s)"):
        for chunk in retrieval:
            st.markdown(
                f"**{chunk.get('rank', '?')}. {html.escape(str(chunk.get('filename', 'Unknown')))}** "
                f"— {page_text(chunk)} · score **{float(chunk.get('similarity') or 0):.3f}**"
            )
            st.caption(str(chunk.get("text", ""))[:1800])


def render_message(message: dict[str, Any]) -> None:
    role = message.get("role", "assistant")
    avatar = "📄" if role != "user" else None
    with st.chat_message(role, avatar=avatar):
        content = message.get("content", "")
        if role == "assistant":
            content = strip_citation_footer(content, message.get("sources"))
        st.markdown(content)
        if role == "user":
            render_attachments(message.get("attachments") or [])
        if role == "assistant":
            meta_bits = []
            if message.get("provider"):
                meta_bits.append(str(message["provider"]).title())
            if message.get("model"):
                meta_bits.append(str(message["model"]))
            if message.get("latency_ms") is not None:
                meta_bits.append(f"{float(message['latency_ms']) / 1000:.1f}s")
            if meta_bits:
                st.caption(" · ".join(meta_bits))
            for warning in message.get("warnings") or []:
                st.warning(warning)
            render_sources(message.get("sources") or [])
            render_retrieval(message.get("retrieval"))


def sidebar_document_card(document: dict[str, Any], prefix: str = "sb") -> None:
    status = document.get("status", "unknown")
    filename = html.escape(str(document.get("original_filename", "document")))
    size_mb = int(document.get("size_bytes") or 0) / (1024 * 1024)
    meta = (
        f"{int(document.get('page_count') or 0)} pages · "
        f"{int(document.get('chunk_count') or 0)} chunks · {size_mb:.2f} MB"
    )
    incompatible = document.get("compatible_with_current_embedding", True) is False
    state_label = {"ready": "Ready", "failed": "Failed", "processing": "Processing"}.get(
        status, status.title()
    )
    row, action = st.columns([0.82, 0.18], vertical_alignment="center", gap="small")
    with row:
        st.markdown(
            f"""
            <div class="doc-row" title="{filename}">
              <span class="doc-icon">▤</span>
              <div class="doc-main">
                <div class="doc-name">{filename}</div>
                <div class="doc-meta">
                  <span class="doc-dot {html.escape(status)}"></span>{state_label} · {meta}
                </div>
                {f'<div class="doc-warn">Different embedding model</div>' if incompatible else ''}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with action:
        with st.popover("⋯", use_container_width=True):
            if st.button(
                "Preview pages",
                key=f"{prefix}-preview-doc-{document['id']}",
                use_container_width=True,
            ):
                st.session_state.preview_doc_id = document["id"]
                st.session_state.preview_request = {}
                st.session_state.preview_result = None
                st.session_state.tool_mode = "preview"
                st.session_state.sidebar_page = "chat"
                st.rerun()
            st.link_button(
                "Download original",
                document_download_url(document["id"]),
                use_container_width=True,
            )
            if st.button(
                "Delete document",
                key=f"{prefix}-delete-{document['id']}",
                use_container_width=True,
            ):
                st.session_state.pending_delete = document["id"]
                st.rerun()

    if status == "failed" and document.get("error_message"):
        st.caption(f"⚠️ {document['error_message']}")
    if st.session_state.pending_delete == document["id"]:
        st.warning("Delete this document and all of its vectors?")
        confirm_col, cancel_col = st.columns(2)
        if confirm_col.button(
            "Confirm", key=f"{prefix}-confirm-{document['id']}", type="primary"
        ):
            try:
                delete_document(document["id"])
                st.session_state.pending_delete = None
                st.session_state.focus_docs = [
                    doc_id for doc_id in st.session_state.focus_docs if doc_id != document["id"]
                ]
                if document["id"] in st.session_state.chat_doc_ids:
                    st.session_state.chat_doc_ids = [
                        doc_id
                        for doc_id in st.session_state.chat_doc_ids
                        if doc_id != document["id"]
                    ]
                    st.session_state.chat_doc_names.pop(document["id"], None)
                    persist_chat_scope()
                st.toast("Document deleted.", icon="🗑️")
                st.rerun()
            except ApiError as exc:
                st.error(exc.message)
        if cancel_col.button("Cancel", key=f"{prefix}-cancel-{document['id']}"):
            st.session_state.pending_delete = None
            st.rerun()


# ------------------------------------------------------------- sidebar widgets
def _nav_item(label: str, page: str, compact: bool) -> None:
    active = st.session_state.sidebar_page == page
    if st.button(
        label,
        key=f"sbnav-{page}",
        use_container_width=True,
        type="primary" if active else "secondary",
        help=label if compact else None,
    ):
        st.session_state.sidebar_page = page
        st.session_state.tool_mode = "chat"
        st.rerun()


def _page_head(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="page-head"><h1>{html.escape(title)}</h1>'
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def _session_stamp(session: dict[str, Any]) -> str:
    moment = _session_moment(session)
    if not moment:
        return "recently"
    return moment.strftime("%b %d, %Y · %H:%M")


def _delete_session(session_id: str) -> None:
    try:
        delete_conversation(session_id)
    except ApiError as exc:
        st.error(exc.message)
        return
    if session_id == st.session_state.session_id:
        _reset_chat(delete_backend=False)
    forget_session_preferences(session_id)
    st.session_state.pending_delete_session = None
    st.toast("Conversation deleted.", icon="🗑️")
    st.rerun()


def render_session_row(
    session: dict[str, Any],
    *,
    prefix: str,
    compact: bool = False,
    show_meta: bool = False,
) -> None:
    session_id = str(session.get("id") or "")
    if not session_id:
        return
    title = str(session.get("title") or "Conversation")
    is_current = session_id == st.session_state.session_id
    pinned = session_id in set(st.session_state.get("pinned_sessions", []))
    archived = session_id in set(st.session_state.get("archived_sessions", []))

    row, menu = st.columns([0.84, 0.16], gap="small", vertical_alignment="center")
    with row:
        if st.button(
            title[:42],
            key=f"{prefix}hist-{session_id}",
            use_container_width=True,
            type="primary" if is_current else "secondary",
            help=title,
        ):
            open_conversation(session_id)
    with menu:
        with st.popover(
            "⋯",
            key=f"{prefix}menu-{session_id}",
            use_container_width=True,
            help="Conversation actions",
        ):
            new_title = st.text_input(
                "Conversation title",
                value=title,
                key=f"{prefix}-rename-title-{session_id}",
                label_visibility="collapsed",
                placeholder="Conversation title",
            )
            if st.button(
                "Rename",
                key=f"{prefix}-rename-{session_id}",
                use_container_width=True,
            ):
                if not new_title.strip():
                    st.warning("A title is required.")
                else:
                    try:
                        rename_conversation(session_id, new_title)
                        st.toast("Conversation renamed.", icon="✏️")
                        st.rerun()
                    except ApiError as exc:
                        st.error(exc.message)

            if st.button(
                "Unpin" if pinned else "Pin",
                key=f"{prefix}-pin-{session_id}",
                use_container_width=True,
            ):
                _toggle_membership("pinned_sessions", session_id)
                st.toast("Pin updated. Pins are stored locally.", icon="📌")
                st.rerun()

            archive_label = "Unarchive" if archived else "Archive"
            if st.button(
                archive_label,
                key=f"{prefix}-archive-{session_id}",
                use_container_width=True,
            ):
                if archived:
                    _toggle_membership("archived_sessions", session_id)
                else:
                    archived_ids = [str(item) for item in st.session_state.archived_sessions]
                    if session_id not in archived_ids:
                        archived_ids.append(session_id)
                    st.session_state.archived_sessions = archived_ids
                    st.session_state.pinned_sessions = [
                        item
                        for item in st.session_state.pinned_sessions
                        if str(item) != session_id
                    ]
                    save_sidebar_preferences()
                st.toast("Archive updated. Archives are stored locally.", icon="🗄️")
                st.rerun()

            if st.button(
                "Delete",
                key=f"{prefix}-delete-{session_id}",
                use_container_width=True,
            ):
                st.session_state.pending_delete_session = session_id
                st.rerun()
            if st.session_state.pending_delete_session == session_id:
                st.warning("Delete this conversation permanently?")
                confirm_col, cancel_col = st.columns(2)
                if confirm_col.button(
                    "Confirm",
                    key=f"{prefix}-confirm-{session_id}",
                    type="primary",
                    use_container_width=True,
                ):
                    _delete_session(session_id)
                if cancel_col.button(
                    "Cancel",
                    key=f"{prefix}-cancel-{session_id}",
                    use_container_width=True,
                ):
                    st.session_state.pending_delete_session = None
                    st.rerun()
    if show_meta:
        st.caption(f"Updated {_session_stamp(session)}")


def render_session_rows(
    sessions: list[dict[str, Any]],
    *,
    prefix: str,
    compact: bool = False,
    view: str = "all",
    query: str = "",
    show_meta: bool = False,
    empty_text: str = "No conversations yet.",
) -> None:
    pinned, groups = group_sessions(
        sessions,
        set(str(item) for item in st.session_state.get("pinned_sessions", [])),
        set(str(item) for item in st.session_state.get("archived_sessions", [])),
        view,
        query,
    )
    group_class = "sb-group" if prefix == "sb" else "page-group-label"
    rendered = 0
    if pinned:
        st.markdown('<div class="sb-group">Pinned</div>', unsafe_allow_html=True)
        for session in pinned:
            render_session_row(session, prefix=prefix, compact=compact, show_meta=show_meta)
            rendered += 1
    for group_name, items in groups.items():
        if not items:
            continue
        st.markdown(
            f'<div class="{group_class}">{html.escape(group_name)}</div>',
            unsafe_allow_html=True,
        )
        for session in items:
            render_session_row(session, prefix=prefix, compact=compact, show_meta=show_meta)
            rendered += 1
    if not rendered:
        st.markdown(
            f'<div class="sb-empty">{html.escape(empty_text)}</div>',
            unsafe_allow_html=True,
        )


def render_upload_controls(origin: str, config: dict[str, Any] | None) -> None:
    max_mb = int((config or {}).get("max_file_size_mb", 20))
    max_files = int((config or {}).get("max_files_per_request", 10))
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True,
        key=f"uploader-{origin}-{st.session_state.uploader_key}",
        help=f"PDF, DOCX, TXT, or CSV · up to {max_mb} MB each · {max_files} files.",
        label_visibility="collapsed",
    )
    if uploaded_files and st.button(
        "Index documents",
        key=f"index-{origin}",
        type="primary",
        use_container_width=True,
    ):
        with st.spinner("Extracting, chunking, and embedding…"):
            try:
                report = upload_documents(uploaded_files)
                st.session_state.upload_report = report
                st.session_state.upload_report_origin = origin
                st.session_state.uploader_key += 1
                st.rerun()
            except ApiError as exc:
                st.error(exc.message)

    report = st.session_state.get("upload_report")
    if report and st.session_state.get("upload_report_origin") == origin:
        for item in report.get("results", []):
            status = item.get("status")
            name = item.get("filename", "file")
            message = item.get("message", "")
            if status == "created":
                st.success(f"{name}: {message}", icon="✅")
            elif status == "duplicate":
                st.warning(f"{name}: {message}", icon="♻️")
            else:
                st.error(f"{name}: {message}", icon="⚠️")
        st.session_state.upload_report = None


def render_sidebar(
    documents: list[dict[str, Any]],
    config: dict[str, Any] | None,
    providers: dict[str, Any] | None,
    health: dict[str, Any] | None,
    sessions: list[dict[str, Any]],
) -> dict[str, Any]:
    compact = bool(st.session_state.sidebar_compact)
    theme = str(st.session_state.get("theme_mode", "light"))
    max_mb = int((config or {}).get("max_file_size_mb", 20))
    max_files = int((config or {}).get("max_files_per_request", 10))
    ready_documents = [doc for doc in documents if doc.get("status") == "ready"]
    ready_ids = [doc["id"] for doc in ready_documents]

    with st.sidebar:
        if compact:
            st.markdown(
                '<span class="dm-compact-marker" style="display:none"></span>',
                unsafe_allow_html=True,
            )
        st.markdown(sidebar_icon_css(theme), unsafe_allow_html=True)

        # -------------------------------------------------------------- brand
        with st.container(key="sb-brand-row"):
            brand_col, collapse_col = st.columns(
                [0.82, 0.18], gap="small", vertical_alignment="center"
            )
            with brand_col:
                st.markdown(
                    """
                    <div class="brand">
                      <div class="brand-mark">D</div>
                      <div class="sb-hide-compact">
                        <div class="brand-name">DocuMind</div>
                        <div class="brand-sub">Document Q&amp;A</div>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with collapse_col:
                if st.button(
                    "Collapse sidebar",
                    key="sb-collapse",
                    help="Expand sidebar" if compact else "Collapse sidebar",
                    use_container_width=True,
                ):
                    st.session_state.sidebar_compact = not compact
                    save_sidebar_preferences()
                    st.rerun()

        if health:
            healthy = health.get("status") == "healthy"
            dot = "dot-ok" if healthy else "dot-warn"
            label = "Connected" if healthy else str(health.get("status", "unknown")).title()
        else:
            dot, label = "dot-err", "Offline"
        with st.container(key="sb-conn"):
            st.markdown(
                f'<div class="conn"><span class="dot {dot}"></span> {label}'
                f'<span style="color:#d4d4d8;">·</span>'
                f'<span>{len(ready_documents)} ready</span></div>',
                unsafe_allow_html=True,
            )

        if st.button(
            "New chat",
            key="sb-new-chat",
            use_container_width=True,
            help="Start a fresh conversation" if compact else None,
        ):
            _reset_chat(delete_backend=False)
            st.session_state.sidebar_page = "chat"
            st.rerun()

        with st.container(key="sb-search"):
            query = st.text_input(
                "Search conversations",
                key="sidebar_search",
                placeholder="Search conversations…",
                label_visibility="collapsed",
                type="search",
            )

        # ---------------------------------------------------------------- nav
        with st.container(key="sb-nav"):
            _nav_item("Chat history", "history", compact)
            _nav_item("My documents", "documents", compact)
            _nav_item("Knowledge base", "knowledge", compact)
            _nav_item("AI agents", "agents", compact)
            _nav_item("Workspaces", "workspaces", compact)
            _nav_item("Favorites", "favorites", compact)
            _nav_item("Archived chats", "archived", compact)

        st.divider()

        # ------------------------------------------------------------ history
        with st.container(key="sb-history-section"):
            pinned_count = len(st.session_state.get("pinned_sessions", []))
            visible_total = len(sessions)
            st.markdown(
                '<div class="sb-section-head"><span>History</span>'
                f'<span class="sb-count">{visible_total}</span></div>',
                unsafe_allow_html=True,
            )
            with st.container(key="sb-history-list"):
                empty_history = (
                    "No conversations match your search."
                    if query.strip()
                    else "No conversations yet. Start a new chat."
                )
                render_session_rows(
                    sessions,
                    prefix="sb",
                    compact=compact,
                    query=query,
                    empty_text=empty_history,
                )
            if pinned_count:
                st.caption(f"{pinned_count} pinned · stored locally")

        st.divider()

        # ----------------------------------------------------------- documents
        with st.container(key="sb-docs-section"):
            st.markdown(
                '<div class="sb-section-head"><span>Documents</span>'
                f'<span class="sb-count">{len(documents)}</span></div>',
                unsafe_allow_html=True,
            )
            report_pending = (
                bool(st.session_state.get("upload_report"))
                and st.session_state.get("upload_report_origin") == "sidebar"
            )
            with st.expander(
                "Upload new",
                expanded=not documents or report_pending,
            ):
                render_upload_controls("sidebar", config)
                st.markdown(
                    '<div class="sb-supported"><b>PDF</b> · <b>DOCX</b> · '
                    "<b>TXT</b> · <b>CSV</b> · indexed into ChromaDB</div>",
                    unsafe_allow_html=True,
                )
            if not documents:
                st.markdown(
                    '<div class="sb-empty">No documents yet. Upload a file to begin.</div>',
                    unsafe_allow_html=True,
                )
            else:
                with st.container(key="sb-doc-list"):
                    for document in documents:
                        sidebar_document_card(document, prefix="sb")

        st.divider()

        # --------------------------------------------------------------- tools
        with st.container(key="sb-tools-section"):
            with st.expander(
                "Tools",
                expanded=st.session_state.tool_mode != "chat"
                and st.session_state.sidebar_page == "chat",
            ):
                for tool_label, mode in (
                    ("Summarize", "summarize"),
                    ("Compare documents", "compare"),
                    ("Evaluation dashboard", "evaluate"),
                    ("Preview pages", "preview"),
                ):
                    if st.button(
                        tool_label,
                        key=f"tool-{mode}",
                        use_container_width=True,
                        type=(
                            "primary"
                            if st.session_state.tool_mode == mode
                            and st.session_state.sidebar_page == "chat"
                            else "secondary"
                        ),
                    ):
                        st.session_state.tool_mode = mode
                        st.session_state.sidebar_page = "chat"
                        if mode == "preview":
                            if not st.session_state.preview_doc_id and ready_documents:
                                st.session_state.preview_doc_id = ready_documents[0]["id"]
                            st.session_state.preview_request = {}
                            st.session_state.preview_result = None
                        st.rerun()
                if (
                    st.session_state.tool_mode != "chat"
                    and st.session_state.sidebar_page == "chat"
                ):
                    if st.button(
                        "Back to chat",
                        key="tool-back-chat",
                        use_container_width=True,
                    ):
                        st.session_state.tool_mode = "chat"
                        st.rerun()

        # ------------------------------------------------------------- settings
        st.session_state.focus_docs = [
            doc_id for doc_id in st.session_state.focus_docs if doc_id in ready_ids
        ]
        focus_labels = {
            doc["id"]: f"{doc['original_filename'][:34]}" for doc in ready_documents
        }
        provider_labels = {"openai": "OpenAI", "gemini": "Google Gemini"}
        configured = (providers or {}).get("available_llm_providers", [])
        current_llm = (providers or {}).get("llm_provider", "gemini")
        llm_provider = current_llm
        focus_docs: list[str] = []
        top_k = int((config or {}).get("top_k", 5))
        threshold: float | None = None
        debug = False
        streaming = _LOCAL_BACKEND
        use_threshold = (config or {}).get("similarity_threshold") is not None

        with st.container(key="sb-bottom"):
            with st.container(key="sb-utils"):
                u_settings, u_help, u_theme = st.columns(3, gap="small")
                with u_settings:
                    with st.popover("Settings", key="sb-settings", use_container_width=True):
                        if configured:
                            default_index = configured.index(current_llm) if current_llm in configured else 0
                            llm_provider = st.selectbox(
                                "Model provider",
                                options=configured,
                                index=default_index,
                                format_func=lambda name: provider_labels.get(name, name),
                                help="Only providers with an API key are available.",
                            )
                        else:
                            st.warning("No AI provider is configured. Add an API key to the backend `.env`.")

                        chat_scope_ids = st.session_state.chat_doc_ids
                        if chat_scope_ids:
                            st.caption(
                                f"Chat scope · {len(chat_scope_ids)} attached document"
                                f"{'s' if len(chat_scope_ids) != 1 else ''}. "
                                "Follow-up questions search only these files."
                            )
                            if st.button(
                                "Clear attachment scope",
                                use_container_width=True,
                                key="clear-chat-scope",
                            ):
                                st.session_state.chat_doc_ids = []
                                st.session_state.chat_doc_names = {}
                                st.session_state.focus_docs = []
                                persist_chat_scope()
                                st.rerun()
                        else:
                            focus_docs = st.multiselect(
                                "Search in",
                                options=ready_ids,
                                format_func=lambda doc_id: focus_labels.get(doc_id, doc_id),
                                key="focus_docs",
                                placeholder="All documents",
                            )
                        top_k = st.slider("Passages to retrieve", 1, 12, int(top_k))
                        use_threshold = st.checkbox(
                            "Apply similarity threshold",
                            value=bool(use_threshold),
                        )
                        if use_threshold:
                            default_threshold = float((config or {}).get("similarity_threshold") or 0.2)
                            threshold = st.slider(
                                "Minimum similarity", 0.0, 0.95, default_threshold, step=0.05
                            )
                        debug = st.checkbox("Show retrieval details", value=False)
                        streaming = st.checkbox(
                            "Stream responses", value=_LOCAL_BACKEND
                        )
                        st.divider()
                        if st.button("Clear this chat", use_container_width=True):
                            _reset_chat(delete_backend=True)
                            st.rerun()

                with u_help:
                    # ---------------------------------------------------------------- help
                    with st.popover("Help & support", key="sb-help", use_container_width=True):
                        st.markdown("**Working locally**")
                        st.caption(
                            "No account or cloud workspace is connected. Conversations and documents "
                            "stay on this machine."
                        )
                        st.markdown(
                            "- Upload **PDF, DOCX, TXT, or CSV** files.\n"
                            "- Ask a question to get a cited answer.\n"
                            "- Use the pin and archive actions to organise chats; those two "
                            "flags are stored locally because the backend has no such fields."
                        )
                        st.caption(
                            f"DocuMind v{html.escape(str((config or {}).get('app_version', '1.0.0')))} · "
                            f"ChromaDB · {sum(int(doc.get('chunk_count') or 0) for doc in ready_documents):,} "
                            "indexed chunks"
                        )

                with u_theme:
                    if st.button(
                        "Light mode" if theme == "dark" else "Dark mode",
                        key="sb-theme",
                        use_container_width=True,
                        help="Switch theme" if compact else None,
                    ):
                        st.session_state.theme_mode = "light" if theme == "dark" else "dark"
                        save_sidebar_preferences()
                        st.rerun()

            # ------------------------------------------------------------- account
            with st.popover(
                "Guest",
                key="sb-profile",
                use_container_width=True,
                help="Local guest profile",
            ):
                st.markdown("**Guest**")
                st.caption("Local workspace · no account connected")
                st.caption(
                    "Authentication is not configured in this build. Logging out clears the "
                    "current chat and local UI state."
                )
                if st.button("Log out", key="sb-logout", use_container_width=True):
                    _reset_chat(delete_backend=False)
                    st.session_state.sidebar_search = ""
                    st.session_state.sidebar_page = "chat"
                    st.toast("Logged out of the local session.", icon="👋")
                    st.rerun()

    return {
        "focus_docs": focus_docs,
        "llm_provider": llm_provider,
        "top_k": top_k,
        "threshold": threshold,
        "debug": debug,
        "streaming": streaming,
        "max_upload_mb": max_mb,
        "max_upload_files": max_files,
    }


# --------------------------------------------------------------------- pages
def render_history_page(sessions: list[dict[str, Any]]) -> None:
    _page_head(
        "Chat history",
        "Open a conversation to continue it. Pin, archive, rename, and delete from "
        "the three-dot menu.",
    )
    if not sessions:
        st.markdown(
            '<div class="page-empty">No conversations yet. Start a new chat from the sidebar.</div>',
            unsafe_allow_html=True,
        )
        return
    render_session_rows(
        sessions,
        prefix="pg",
        show_meta=True,
        empty_text="No conversations match your search.",
    )


def render_documents_page(
    documents: list[dict[str, Any]], config: dict[str, Any] | None
) -> None:
    ready = [doc for doc in documents if doc.get("status") == "ready"]
    total_chunks = sum(int(doc.get("chunk_count") or 0) for doc in ready)
    _page_head(
        "My documents",
        "Everything indexed for retrieval. Upload a file and it is extracted, "
        "chunked, and embedded automatically.",
    )
    st.markdown(
        '<div class="stat-grid">'
        f'<div class="stat-card"><div class="stat-value">{len(documents)}</div>'
        '<div class="stat-label">Documents</div></div>'
        f'<div class="stat-card"><div class="stat-value">{len(ready)}</div>'
        '<div class="stat-label">Ready</div></div>'
        f'<div class="stat-card"><div class="stat-value">{total_chunks:,}</div>'
        '<div class="stat-label">Indexed chunks</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    report_pending = (
        bool(st.session_state.get("upload_report"))
        and st.session_state.get("upload_report_origin") == "page"
    )
    with st.expander(
        "Upload documents",
        expanded=not documents or report_pending,
    ):
        render_upload_controls("page", config)
        st.caption("Supported formats: PDF, DOCX, TXT, CSV.")
    if not documents:
        st.markdown(
            '<div class="page-empty">No documents yet. Upload a PDF, DOCX, TXT, or CSV file above.</div>',
            unsafe_allow_html=True,
        )
        return
    for document in documents:
        sidebar_document_card(document, prefix="pg")


def render_knowledge_page(documents: list[dict[str, Any]]) -> None:
    ready = [doc for doc in documents if doc.get("status") == "ready"]
    pages = sum(int(doc.get("page_count") or 0) for doc in ready)
    chunks = sum(int(doc.get("chunk_count") or 0) for doc in ready)
    incompatible = [
        doc for doc in ready if doc.get("compatible_with_current_embedding", True) is False
    ]
    _page_head(
        "Knowledge base",
        "This view is generated from the live ChromaDB index and the documents in "
        "your library. Nothing here is simulated.",
    )
    st.markdown(
        '<div class="stat-grid">'
        f'<div class="stat-card"><div class="stat-value">{len(ready)}</div>'
        '<div class="stat-label">Indexed documents</div></div>'
        f'<div class="stat-card"><div class="stat-value">{pages:,}</div>'
        '<div class="stat-label">Pages extracted</div></div>'
        f'<div class="stat-card"><div class="stat-value">{chunks:,}</div>'
        '<div class="stat-label">Searchable chunks</div></div>'
        f'<div class="stat-card"><div class="stat-value">{len(incompatible)}</div>'
        '<div class="stat-label">Embedding mismatches</div></div>'
        "</div>",
        unsafe_allow_html=True,
    )
    if not ready:
        st.markdown(
            '<div class="page-empty">The knowledge base is empty. Upload a document to index it.</div>',
            unsafe_allow_html=True,
        )
        return
    st.markdown('<div class="page-group-label">Indexed sources</div>', unsafe_allow_html=True)
    for document in ready:
        name = html.escape(str(document.get("original_filename", "document")))
        status = "Ready" if document.get("compatible_with_current_embedding", True) else "Re-embed needed"
        st.markdown(
            f'<div class="page-row"><div class="page-row-main">'
            f'<div class="page-row-title">{name}</div>'
            f'<div class="page-row-meta">{int(document.get("page_count") or 0)} pages · '
            f'{int(document.get("chunk_count") or 0)} chunks</div></div>'
            f'<span class="page-badge">{status}</span></div>',
            unsafe_allow_html=True,
        )
    st.markdown(
        '<div class="page-note">Knowledge base entries come from the same documents '
        "used for chat. Remove a document from My documents to remove its vectors.</div>",
        unsafe_allow_html=True,
    )


def render_favorites_page(sessions: list[dict[str, Any]]) -> None:
    _page_head(
        "Favorites",
        "Pinned conversations appear here and at the top of the sidebar.",
    )
    render_session_rows(
        sessions,
        prefix="pg",
        view="favorites",
        show_meta=True,
        empty_text=(
            "No favorites yet. Open a conversation's three-dot menu and choose Pin. "
            "Pins are stored locally in this app because the backend has no pin field."
        ),
    )
    st.markdown(
        '<div class="page-note">Pin state is local to this installation. It survives '
        "restarts but is not shared between devices.</div>",
        unsafe_allow_html=True,
    )


def render_archived_page(sessions: list[dict[str, Any]]) -> None:
    _page_head(
        "Archived chats",
        "Archived conversations are hidden from the sidebar. Unarchive to restore one.",
    )
    render_session_rows(
        sessions,
        prefix="pg",
        view="archived",
        show_meta=True,
        empty_text="Nothing is archived. Use a conversation's three-dot menu to archive it.",
    )
    st.markdown(
        '<div class="page-note">Archive state is local to this installation and does '
        "not delete the conversation from the backend.</div>",
        unsafe_allow_html=True,
    )


def render_placeholder_page(page: str) -> None:
    if page == "agents":
        _page_head(
            "AI agents",
            "This is an integration point, not a working feature in this build.",
        )
        st.markdown(
            '<div class="page-empty">No agent runtime is connected. DocuMind does not '
            "create autonomous agents or run background tasks, so this page does not "
            "show mock agents.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "**Available today**\n\n"
            "- Grounded document Q&A with page citations\n"
            "- Summarize, compare, preview, and evaluation tools\n"
            "- Local conversation history and document management",
        )
    else:
        _page_head(
            "Workspaces",
            "This is an integration point, not a working feature in this build.",
        )
        st.markdown(
            '<div class="page-empty">No workspace or team backend is configured. '
            "This installation runs as a single local workspace.</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            "**Current model**\n\n"
            "- One local library of documents\n"
            "- One conversation history\n"
            "- No accounts, sharing, or roles",
        )


def render_sidebar_page(
    page: str,
    documents: list[dict[str, Any]],
    sessions: list[dict[str, Any]],
    config: dict[str, Any] | None,
) -> None:
    if page == "history":
        render_history_page(sessions)
    elif page == "documents":
        render_documents_page(documents, config)
    elif page == "knowledge":
        render_knowledge_page(documents)
    elif page == "favorites":
        render_favorites_page(sessions)
    elif page == "archived":
        render_archived_page(sessions)
    elif page in {"agents", "workspaces"}:
        render_placeholder_page(page)
    else:
        st.session_state.sidebar_page = "chat"
        st.rerun()


# --------------------------------------------------------------------------- chat
def append_assistant_message(message: dict[str, Any]) -> None:
    st.session_state.messages.append(message)


def handle_prompt(
    prompt: str,
    settings: dict[str, Any],
    documents: list[dict[str, Any]],
    files: list[Any] | None = None,
) -> None:
    attached_files = [uploaded for uploaded in (files or []) if uploaded is not None]
    prompt = (prompt or "").strip()
    if not prompt and not attached_files:
        return
    if not prompt:
        prompt = "Summarize the attached document(s)."

    max_upload_mb = int(settings.get("max_upload_mb") or 20)
    max_upload_files = int(settings.get("max_upload_files") or 10)
    valid_files: list[Any] = []
    validation_errors: list[str] = []
    if attached_files:
        valid_files, validation_errors = validate_attachments(
            attached_files, max_upload_mb, max_upload_files
        )

    # Show the attachments that will actually be used; keep originals visible
    # when every attachment was rejected so the error still makes sense.
    attachment_meta = [
        {"name": str(uploaded.name), "size": attachment_size(uploaded)}
        for uploaded in (valid_files or attached_files)
    ]
    st.session_state.messages.append(
        {"role": "user", "content": prompt, "attachments": attachment_meta}
    )
    with st.chat_message("user"):
        st.markdown(prompt)
        render_attachments(attachment_meta)

    sources: list[dict[str, Any]] = []
    retrieval: list[dict[str, Any]] | None = None
    warnings: list[str] = []
    upload_warnings: list[str] = list(validation_errors)
    server_warnings: list[str] = []
    meta: dict[str, Any] = {}

    with st.chat_message("assistant", avatar="📄"):
        upload_status = st.empty()
        if attached_files:
            if not valid_files:
                upload_status.empty()
                for error in validation_errors:
                    st.error(error)
                st.error("The question was not sent because no attachments could be used.")
                return

            upload_status.caption(
                f"Uploading and indexing {len(valid_files)} document"
                f"{'s' if len(valid_files) != 1 else ''}…"
            )
            try:
                indexed, upload_errors = upload_attachments(valid_files)
            except ApiError as exc:
                upload_status.empty()
                st.error(exc.message)
                return

            upload_warnings.extend(upload_errors)
            if not indexed:
                upload_status.empty()
                for error in upload_errors:
                    st.error(error)
                st.error("None of the attachments could be indexed, so the question was not sent.")
                return

            remember_chat_documents(indexed)
            upload_status.caption(
                f"Indexed {len(indexed)} document{'s' if len(indexed) != 1 else ''}."
            )
        else:
            upload_status.empty()

        # Conversation scope: explicit attachments win over the sidebar filter.
        scope_ids = list(st.session_state.chat_doc_ids) or list(
            settings.get("focus_docs") or []
        )
        payload: dict[str, Any] = {
            "question": prompt,
            "top_k": settings["top_k"],
            "llm_provider": settings["llm_provider"],
            "debug": settings["debug"],
        }
        if scope_ids:
            payload["document_ids"] = scope_ids
        if settings["threshold"] is not None:
            payload["similarity_threshold"] = settings["threshold"]
        if st.session_state.session_id:
            payload["session_id"] = st.session_state.session_id

        stream_error: str | None = None
        if settings["streaming"]:
            thinking = st.empty()
            thinking.caption("Searching your documents…")
            time.sleep(0.05)
            placeholder = st.empty()
            answer = ""
            got_done = False
            try:
                with requests.post(
                    f"{API_BASE}/chat/stream",
                    json=payload,
                    timeout=STREAM_TIMEOUT,
                    stream=True,
                ) as response:
                    if response.status_code >= 400:
                        raise _error_from_response(response)
                    for event_name, data in _iter_sse(response):
                        if event_name == "sources":
                            sources = data.get("sources") or []
                            server_warnings = list(data.get("warnings") or [])
                            warnings = upload_warnings + server_warnings
                            if data.get("session_id"):
                                _set_session(str(data["session_id"]))
                            thinking.caption(f"Reading {len(sources)} passage(s)…")
                        elif event_name == "token":
                            answer += str(data.get("text", ""))
                            placeholder.markdown(answer + "▌")
                        elif event_name == "done":
                            got_done = True
                            meta = data
                            if data.get("sources"):
                                sources = data["sources"]
                            if data.get("answer"):
                                answer = strip_citation_footer(
                                    str(data["answer"]), sources
                                )
                                placeholder.markdown(answer)
                            retrieval = data.get("retrieval")
                            if "warnings" in data:
                                server_warnings = list(data.get("warnings") or [])
                            warnings = upload_warnings + server_warnings
                        elif event_name == "error":
                            raise ApiError(str(data.get("message", "Generation failed.")))
                if not got_done:
                    raise requests.RequestException("Stream ended before completion.")
                thinking.empty()
                answer = strip_citation_footer(answer, sources)
                placeholder.markdown(answer)
            except (ApiError, requests.RequestException) as exc:
                thinking.empty()
                placeholder.empty()
                stream_error = (
                    exc.message
                    if isinstance(exc, ApiError)
                    else "The response stream was interrupted."
                )

        if not settings["streaming"] or stream_error:
            if stream_error:
                st.caption("Streaming was interrupted — fetching the full answer…")
            answer = ""
            with st.spinner("Searching your documents…"):
                try:
                    data = api_request("POST", "/chat/query", json=payload)
                except ApiError as exc:
                    if stream_error:
                        st.error(stream_error)
                    st.error(exc.message)
                    return
            answer = str(data.get("answer", ""))
            sources = data.get("sources") or []
            answer = strip_citation_footer(answer, sources)
            retrieval = data.get("retrieval")
            server_warnings = list(data.get("warnings") or [])
            warnings = upload_warnings + server_warnings
            meta = data
            if data.get("session_id"):
                _set_session(str(data["session_id"]))
            st.markdown(answer)

        meta_bits = [
            str(meta.get("provider", settings["llm_provider"])).title(),
            str(meta.get("model", "")),
            f"{float(meta.get('latency_ms') or 0) / 1000:.1f}s",
        ]
        st.caption(" · ".join(bit for bit in meta_bits if bit))
        for warning in warnings:
            st.warning(warning)
        render_sources(sources)
        render_retrieval(retrieval)

    append_assistant_message(
        {
            "role": "assistant",
            "content": answer,
            "sources": sources,
            "retrieval": retrieval,
            "provider": meta.get("provider"),
            "model": meta.get("model"),
            "latency_ms": meta.get("latency_ms"),
            "insufficient_context": bool(meta.get("insufficient_context")),
            "warnings": warnings,
        }
    )
    st.rerun()


# --------------------------------------------------------------------------- tools
EVALUATION_EXAMPLE = """[
  {
    "question": "What is the refund window?",
    "expected_answer": "30 days",
    "expected_keywords": ["30 days"],
    "expected_document_ids": []
  }
]"""

METRIC_SPECS = [
    ("Retrieval hit", "retrieval_hit_rate", True),
    ("Citation rate", "citation_rate", True),
    ("Keyword recall", "keyword_recall", True),
    ("Answer F1", "answer_f1", True),
    ("Grounding", "grounding_score", True),
    ("Insufficient", "insufficient_context_rate", True),
    ("Avg latency", "avg_latency_ms", False),
]


def _tool_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="tool-hero"><h1>{html.escape(title)}</h1>'
        f"<p>{html.escape(subtitle)}</p></div>",
        unsafe_allow_html=True,
    )


def _back_to_chat(key: str) -> None:
    if st.button("← Back to chat", key=key):
        st.session_state.tool_mode = "chat"
        st.rerun()


def _provider_select(
    providers: dict[str, Any] | None,
    key: str,
    *,
    fallback: str = "gemini",
) -> str | None:
    configured = list((providers or {}).get("available_llm_providers") or [])
    current = str((providers or {}).get("llm_provider") or fallback)
    if not configured:
        st.warning("No AI provider is configured. Add an API key to the backend `.env`.")
        return None
    index = configured.index(current) if current in configured else 0
    return st.selectbox(
        "Model provider",
        options=configured,
        index=index,
        format_func=lambda name: {"openai": "OpenAI", "gemini": "Google Gemini"}.get(name, name),
        key=key,
    )


def _metric_cards(metrics: dict[str, Any]) -> None:
    cards: list[str] = []
    for label, key, is_percent in METRIC_SPECS:
        value = metrics.get(key)
        if value is None:
            rendered = "—"
        elif is_percent:
            rendered = f"{float(value):.0%}"
        else:
            rendered = f"{float(value):,.0f} ms"
        cards.append(
            f'<div class="metric-card"><div class="metric-value">{rendered}</div>'
            f'<div class="metric-label">{html.escape(label)}</div></div>'
        )
    st.markdown(f'<div class="metric-grid">{"".join(cards)}</div>', unsafe_allow_html=True)


def _metric_chart(metrics: dict[str, Any]) -> None:
    values = [float(metrics.get(key) or 0.0) for _, key, percent in METRIC_SPECS if percent]
    labels = [label for label, _, percent in METRIC_SPECS if percent]
    if not values:
        return
    st.bar_chart({"score": values}, height=220)
    st.caption(" · ".join(f"{label} {value:.0%}" for label, value in zip(labels, values)))


def _parse_cases_json(raw: str) -> list[dict[str, Any]]:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Cases must be valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Cases must be a non-empty JSON array.")
    cases: list[dict[str, Any]] = []
    for index, item in enumerate(parsed, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Case {index} must be a JSON object.")
        question = str(item.get("question") or "").strip()
        if not question:
            raise ValueError(f"Case {index} is missing a question.")
        case: dict[str, Any] = {"question": question}
        expected_answer = str(item.get("expected_answer") or "").strip()
        if expected_answer:
            case["expected_answer"] = expected_answer
        keywords = item.get("expected_keywords") or []
        if not isinstance(keywords, list):
            raise ValueError(f"Case {index} expected_keywords must be a list.")
        case["expected_keywords"] = [str(keyword) for keyword in keywords if str(keyword).strip()]
        document_ids = item.get("expected_document_ids") or []
        if not isinstance(document_ids, list):
            raise ValueError(f"Case {index} expected_document_ids must be a list.")
        case["expected_document_ids"] = [
            str(document_id) for document_id in document_ids if str(document_id).strip()
        ]
        cases.append(case)
    return cases


def _ready_documents(documents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [document for document in documents if document.get("status") == "ready"]


def _document_label(document: dict[str, Any]) -> str:
    return f"{document['original_filename'][:42]} · {int(document.get('page_count') or 0)}p"


def render_summary_tool(
    documents: list[dict[str, Any]], providers: dict[str, Any] | None
) -> None:
    _tool_header(
        "Summarize documents",
        "Short, medium, or detailed summaries with page-wise, section-wise, or multi-document output.",
    )
    _back_to_chat("summary-back")
    ready = _ready_documents(documents)
    if not ready:
        st.info("Upload and index at least one document to generate a summary.")
        return

    options = [document["id"] for document in ready]
    labels = {document["id"]: _document_label(document) for document in ready}
    default_ids = [options[0]] if options else []
    document_ids = st.multiselect(
        "Documents",
        options=options,
        default=default_ids,
        format_func=lambda document_id: labels.get(document_id, document_id),
        key="summary-documents",
    )
    style = st.selectbox(
        "Summary length",
        options=["short", "medium", "detailed"],
        index=1,
        format_func=lambda value: {"short": "Short", "medium": "Medium", "detailed": "Detailed"}[value],
        key="summary-style",
    )
    granularity = st.selectbox(
        "Structure",
        options=["document", "page", "section", "multi"],
        index=0,
        format_func=lambda value: {
            "document": "Whole document",
            "page": "Page groups",
            "section": "Detected sections",
            "multi": "Each document + combined",
        }[value],
        key="summary-granularity",
    )

    page_start = page_end = None
    if len(document_ids) == 1:
        use_range = st.checkbox("Limit to a page range", key="summary-use-range")
        if use_range:
            page_col, end_col = st.columns(2)
            page_start = page_col.number_input(
                "First page", min_value=1, value=1, step=1, key="summary-page-start"
            )
            page_end = end_col.number_input(
                "Last page", min_value=1, value=1, step=1, key="summary-page-end"
            )
    provider = _provider_select(providers, "summary-provider")

    if st.button("Generate summary", type="primary", key="summary-generate"):
        if not document_ids:
            st.error("Select at least one document.")
        elif page_start is not None and page_end is not None and page_start > page_end:
            st.error("The first page must not be greater than the last page.")
        else:
            payload: dict[str, Any] = {
                "document_ids": document_ids,
                "style": style,
                "granularity": granularity,
            }
            if page_start is not None and page_end is not None:
                payload["page_start"] = int(page_start)
                payload["page_end"] = int(page_end)
            if provider:
                payload["llm_provider"] = provider
            with st.spinner("Reading pages and writing the grounded summary…"):
                try:
                    st.session_state.summary_result = request_summary(payload)
                except ApiError as exc:
                    st.session_state.summary_result = None
                    st.error(exc.message)

    result = st.session_state.summary_result
    if not result:
        return
    st.success("Summary generated from the selected document pages.", icon="✅")
    st.markdown(result.get("summary", ""))
    st.caption(
        f"{str(result.get('provider', '')).title()} · {result.get('model', '')} · "
        f"{float(result.get('latency_ms') or 0) / 1000:.1f}s · "
        f"{len(result.get('sections') or [])} section(s)"
    )
    for warning in result.get("warnings") or []:
        st.warning(warning)
    for section in result.get("sections") or []:
        page_label = section.get("label") or "section"
        with st.expander(f"{section.get('filename', 'document')} · {page_label}"):
            st.markdown(section.get("summary", ""))


def render_comparison_tool(
    documents: list[dict[str, Any]], providers: dict[str, Any] | None
) -> None:
    _tool_header(
        "Compare documents",
        "Structured similarities, differences, missing information, and real citations for each aspect.",
    )
    _back_to_chat("compare-back")
    ready = _ready_documents(documents)
    if len(ready) < 2:
        st.info("Upload and index at least two documents to compare them.")
        return

    options = [document["id"] for document in ready]
    labels = {document["id"]: _document_label(document) for document in ready}
    document_ids = st.multiselect(
        "Documents to compare",
        options=options,
        default=options[:2],
        format_func=lambda document_id: labels.get(document_id, document_id),
        key="compare-documents",
    )
    aspects_text = st.text_area(
        "Aspects to compare",
        placeholder="refund policy, shipping times, eligibility requirements",
        help="Separate aspects with commas or new lines. Leave blank for a useful default set.",
        key="compare-aspects",
    )
    top_k = st.slider("Passages per document per aspect", 1, 8, 3, key="compare-topk")
    provider = _provider_select(providers, "compare-provider")

    if st.button("Compare documents", type="primary", key="compare-generate"):
        if len(document_ids) < 2:
            st.error("Select at least two documents.")
        else:
            aspects = [
                part.strip()
                for part in re.split(r"[\n,]+", aspects_text)
                if part.strip()
            ][:8]
            payload: dict[str, Any] = {
                "document_ids": document_ids,
                "aspects": aspects,
                "top_k": int(top_k),
            }
            if provider:
                payload["llm_provider"] = provider
            with st.spinner("Retrieving evidence and comparing each aspect…"):
                try:
                    st.session_state.comparison_result = request_comparison(payload)
                except ApiError as exc:
                    st.session_state.comparison_result = None
                    st.error(exc.message)

    result = st.session_state.comparison_result
    if not result:
        return
    st.success("Comparison complete.", icon="✅")
    st.markdown(result.get("overall_summary", ""))
    st.caption(
        f"{str(result.get('provider', '')).title()} · {result.get('model', '')} · "
        f"{float(result.get('latency_ms') or 0) / 1000:.1f}s"
    )
    for warning in result.get("warnings") or []:
        st.warning(warning)
    for aspect in result.get("aspects") or []:
        with st.expander(f"🔎 {aspect.get('aspect', 'Aspect')}", expanded=True):
            similarities = aspect.get("similarities") or []
            if similarities:
                st.markdown("**Similarities**")
                for item in similarities:
                    st.markdown(f"- {item}")
            differences = aspect.get("differences") or []
            if differences:
                st.markdown("**Differences**")
                for difference in differences:
                    citation = " ".join(
                        f"[{label}]" for label in difference.get("citation_labels") or []
                    )
                    st.markdown(
                        f'<div class="compare-diff">'
                        f'<span class="compare-doc">{html.escape(str(difference.get("filename", "document")))}</span> — '
                        f'{html.escape(str(difference.get("statement", "")))} '
                        f'<b>{html.escape(citation)}</b></div>',
                        unsafe_allow_html=True,
                    )
            missing = aspect.get("missing_information") or []
            if missing:
                st.markdown("**Missing information**")
                for item in missing:
                    st.warning(item)
            if aspect.get("raw_analysis"):
                st.markdown("**Model analysis (unstructured)**")
                st.markdown(aspect["raw_analysis"])
            render_sources(aspect.get("sources") or [])


def _highlighted_page_html(
    text: str, page_number: int, highlights: list[dict[str, Any]]
) -> str:
    ranges = sorted(
        (int(item["start"]), int(item["end"]))
        for item in highlights
        if int(item.get("page_number") or 0) == page_number
        and 0 <= int(item.get("start") or 0) < int(item.get("end") or 0) <= len(text)
    )
    parts: list[str] = []
    position = 0
    for start, end in ranges:
        if start < position:
            continue
        parts.append(html.escape(text[position:start]))
        parts.append(f"<mark>{html.escape(text[start:end])}</mark>")
        position = end
    parts.append(html.escape(text[position:]))
    return "".join(parts)


def render_preview_tool(documents: list[dict[str, Any]]) -> None:
    _tool_header(
        "Preview document pages",
        "Read the exact stored page text behind a citation, with matching text highlighted.",
    )
    _back_to_chat("preview-back")
    ready = _ready_documents(documents)
    if not ready:
        st.info("Upload and index a document to preview its pages.")
        return

    options = [document["id"] for document in ready]
    labels = {document["id"]: _document_label(document) for document in ready}
    default_id = st.session_state.preview_doc_id
    default_index = options.index(default_id) if default_id in options else 0
    document_id = st.selectbox(
        "Document",
        options=options,
        index=default_index,
        format_func=lambda value: labels.get(value, value),
        key=f"preview-document-{default_id or 'default'}",
    )
    if document_id != st.session_state.preview_doc_id:
        st.session_state.preview_doc_id = document_id
        st.session_state.preview_request = {}
        st.session_state.preview_result = None

    request = st.session_state.preview_request or {}
    show_all = st.checkbox("Preview multiple pages", value=not request.get("page"), key="preview-all")
    page = None
    if not show_all:
        page = int(
            st.number_input(
                "Page number",
                min_value=1,
                value=int(request.get("page") or 1),
                step=1,
                key="preview-page-number",
            )
        )
    highlight = st.text_input(
        "Highlight text",
        value=str(request.get("highlight") or ""),
        placeholder="Paste a citation snippet to locate it on the page",
        key="preview-highlight",
    )

    if st.button("Load preview", type="primary", key="preview-load"):
        with st.spinner("Reading stored pages…"):
            try:
                st.session_state.preview_result = fetch_preview(
                    document_id,
                    page=page,
                    max_pages=8,
                    highlight=highlight,
                )
            except ApiError as exc:
                st.session_state.preview_result = {"error": exc.message}
                st.error(exc.message)

    if st.session_state.preview_result is None and st.session_state.preview_request is not None:
        with st.spinner("Reading stored pages…"):
            try:
                st.session_state.preview_result = fetch_preview(
                    document_id,
                    page=request.get("page"),
                    max_pages=8,
                    highlight=request.get("highlight"),
                )
            except ApiError as exc:
                st.session_state.preview_result = {"error": exc.message}

    result = st.session_state.preview_result
    if not result:
        return
    if result.get("error"):
        st.error(result["error"])
        return

    st.link_button(
        "Download original",
        document_download_url(document_id),
        use_container_width=False,
    )
    st.caption(
        f"{result.get('filename', 'document')} · {int(result.get('page_count') or 0)} page(s)"
        + (" · preview truncated" if result.get("truncated") else "")
    )
    for item in result.get("pages") or []:
        page_number = int(item.get("page_number") or 1)
        st.markdown(
            f'<div class="preview-label">Page {page_number}</div>',
            unsafe_allow_html=True,
        )
        body = _highlighted_page_html(
            str(item.get("text") or ""),
            page_number,
            result.get("highlights") or [],
        )
        st.markdown(f'<div class="preview-page">{body}</div>', unsafe_allow_html=True)


def render_evaluation_tool(
    documents: list[dict[str, Any]],
    providers: dict[str, Any] | None,
) -> None:
    _tool_header(
        "RAG evaluation dashboard",
        "Run your own question sets against the live pipeline and track real retrieval, citation, and grounding metrics.",
    )
    _back_to_chat("evaluate-back")
    try:
        datasets = fetch_datasets()
    except ApiError as exc:
        st.error(f"Could not load evaluation datasets: {exc.message}")
        return
    dataset_ids = [dataset["id"] for dataset in datasets]
    dataset_labels = {
        dataset["id"]: f"{dataset['name']} · {dataset['case_count']} case(s)"
        for dataset in datasets
    }
    dataset_tab, run_tab, history_tab = st.tabs(["Datasets", "Run evaluation", "History"])

    with dataset_tab:
        if datasets:
            selected = st.selectbox(
                "Dataset",
                options=dataset_ids,
                format_func=lambda value: dataset_labels.get(value, value),
                key="eval-dataset-select",
            )
            try:
                detail = fetch_dataset(selected)
            except ApiError as exc:
                st.error(exc.message)
                detail = None
            if detail:
                st.dataframe(
                    [
                        {
                            "Question": case["question"],
                            "Expected answer": case.get("expected_answer") or "",
                            "Keywords": ", ".join(case.get("expected_keywords") or []),
                            "Expected documents": len(case.get("expected_document_ids") or []),
                        }
                        for case in detail.get("cases") or []
                    ],
                    use_container_width=True,
                    hide_index=True,
                )
                with st.expander("Add cases to this dataset"):
                    raw = st.text_area(
                        "Cases (JSON array)",
                        value=EVALUATION_EXAMPLE,
                        height=180,
                        key="eval-add-json",
                    )
                    if st.button("Add cases", key="eval-add-button"):
                        try:
                            cases = _parse_cases_json(raw)
                            add_dataset_cases(selected, cases)
                            st.toast(f"Added {len(cases)} case(s).", icon="✅")
                            st.rerun()
                        except (ValueError, ApiError) as exc:
                            st.error(str(exc))
                if st.button("Delete dataset", key="eval-delete-dataset"):
                    st.session_state.pending_delete_dataset = selected
                    st.rerun()
                if st.session_state.get("pending_delete_dataset") == selected:
                    st.warning("Delete this dataset and all of its historical runs?")
                    confirm_col, cancel_col = st.columns(2)
                    if confirm_col.button(
                        "Confirm delete", type="primary", key="eval-confirm-delete"
                    ):
                        try:
                            delete_dataset(selected)
                            st.session_state.pending_delete_dataset = None
                            st.session_state.eval_result = None
                            st.toast("Dataset deleted.", icon="🗑️")
                            st.rerun()
                        except ApiError as exc:
                            st.error(exc.message)
                    if cancel_col.button("Cancel", key="eval-cancel-delete"):
                        st.session_state.pending_delete_dataset = None
                        st.rerun()

        with st.expander("Create a dataset", expanded=not datasets):
            name = st.text_input("Dataset name", key="eval-new-name")
            description = st.text_input("Description", key="eval-new-description")
            raw = st.text_area(
                "Cases (JSON array)",
                value=EVALUATION_EXAMPLE,
                height=220,
                key="eval-new-cases",
            )
            if st.button("Create dataset", type="primary", key="eval-create"):
                try:
                    cases = _parse_cases_json(raw)
                    created = create_dataset(
                        {
                            "name": name.strip(),
                            "description": description.strip() or None,
                            "cases": cases,
                        }
                    )
                    st.toast(f"Created '{created['name']}'.", icon="✅")
                    st.rerun()
                except (ValueError, ApiError) as exc:
                    st.error(str(exc))

    with run_tab:
        if not datasets:
            st.info("Create a dataset first.")
        else:
            selected = st.selectbox(
                "Dataset to run",
                options=dataset_ids,
                format_func=lambda value: dataset_labels.get(value, value),
                key="eval-run-dataset",
            )
            ready = _ready_documents(documents)
            document_options = [document["id"] for document in ready]
            document_labels = {
                document["id"]: document["original_filename"] for document in ready
            }
            scope = st.multiselect(
                "Corpus scope (optional)",
                options=document_options,
                format_func=lambda value: document_labels.get(value, value),
                help="Leave empty to use each case's expected documents, or the whole corpus.",
                key="eval-run-scope",
            )
            top_k = st.slider("Passages to retrieve", 1, 12, 5, key="eval-run-topk")
            provider = _provider_select(providers, "eval-run-provider")
            if st.button("Run evaluation", type="primary", key="eval-run-button"):
                payload: dict[str, Any] = {"top_k": int(top_k)}
                if scope:
                    payload["document_ids"] = scope
                if provider:
                    payload["llm_provider"] = provider
                with st.spinner("Running every case through the live RAG pipeline…"):
                    try:
                        st.session_state.eval_result = run_evaluation(selected, payload)
                    except ApiError as exc:
                        st.session_state.eval_result = None
                        st.error(exc.message)

            result = st.session_state.eval_result
            if result and result.get("dataset_id") == selected:
                st.success(
                    f"Run completed · {result.get('metrics', {}).get('case_count', 0)} case(s).",
                    icon="✅",
                )
                _metric_cards(result.get("metrics") or {})
                _metric_chart(result.get("metrics") or {})
                for index, case in enumerate(result.get("results") or [], start=1):
                    metrics = case.get("metrics") or {}
                    grounding = metrics.get("grounding_score")
                    suffix = f" · grounding {float(grounding):.0%}" if grounding is not None else ""
                    with st.expander(f"{index}. {str(case.get('question', ''))[:90]}{suffix}"):
                        st.markdown(case.get("answer", ""))
                        if case.get("expected_answer"):
                            st.caption(f"Expected answer: {case['expected_answer']}")
                        st.caption(
                            f"retrieval hit {metrics.get('retrieval_hit')} · "
                            f"keyword recall {metrics.get('keyword_recall')} · "
                            f"answer F1 {metrics.get('answer_f1')} · "
                            f"grounding {metrics.get('grounding_score')}"
                        )
                        render_sources(case.get("sources") or [])

    with history_tab:
        if not datasets:
            st.info("No datasets yet.")
        else:
            filter_options = ["all"] + dataset_ids
            filter_value = st.selectbox(
                "Filter runs by dataset",
                options=filter_options,
                format_func=lambda value: "All datasets" if value == "all" else dataset_labels.get(value, value),
                key="eval-history-filter",
            )
            try:
                runs = fetch_runs(None if filter_value == "all" else filter_value)
            except ApiError as exc:
                st.error(exc.message)
                runs = []
            if not runs:
                st.info("No evaluation runs have been recorded yet.")
            else:
                run_labels = {
                    run["id"]: (
                        f"{str(run.get('started_at', ''))[:19].replace('T', ' ')} · "
                        f"{run.get('status')} · {run.get('metrics', {}).get('case_count', 0)} cases"
                    )
                    for run in runs
                }
                selected_run = st.selectbox(
                    "Run",
                    options=[run["id"] for run in runs],
                    format_func=lambda value: run_labels.get(value, value),
                    key="eval-history-run",
                )
                try:
                    detail = fetch_run(selected_run)
                except ApiError as exc:
                    st.error(exc.message)
                    detail = None
                if detail:
                    if detail.get("status") == "failed":
                        st.error(detail.get("error_message") or "This run failed.")
                    _metric_cards(detail.get("metrics") or {})
                    _metric_chart(detail.get("metrics") or {})
                    st.dataframe(
                        [
                            {
                                "Question": case.get("question"),
                                "Retrieval hit": (case.get("metrics") or {}).get("retrieval_hit"),
                                "Citation": (case.get("metrics") or {}).get("citation_present"),
                                "Keyword recall": (case.get("metrics") or {}).get("keyword_recall"),
                                "Answer F1": (case.get("metrics") or {}).get("answer_f1"),
                                "Grounding": (case.get("metrics") or {}).get("grounding_score"),
                                "Latency (ms)": case.get("latency_ms"),
                            }
                            for case in detail.get("results") or []
                        ],
                        use_container_width=True,
                        hide_index=True,
                    )


def render_tool_page(
    mode: str,
    documents: list[dict[str, Any]],
    providers: dict[str, Any] | None,
) -> None:
    if mode == "summarize":
        render_summary_tool(documents, providers)
    elif mode == "compare":
        render_comparison_tool(documents, providers)
    elif mode == "preview":
        render_preview_tool(documents)
    elif mode == "evaluate":
        render_evaluation_tool(documents, providers)
    else:
        st.session_state.tool_mode = "chat"
        st.rerun()


# --------------------------------------------------------------------------- page
def main() -> None:
    init_state()
    restore_session_from_url()
    inject_styles()
    if st.session_state.theme_mode == "dark":
        st.markdown(
            '<span class="dm-dark-marker" style="display:none"></span>',
            unsafe_allow_html=True,
        )

    try:
        config = fetch_config()
    except ApiError as exc:
        st.error(f"Backend unavailable: {exc.message}")
        st.stop()

    try:
        providers = fetch_providers()
    except ApiError:
        providers = None
    health = fetch_health()

    try:
        documents = fetch_documents()
    except ApiError as exc:
        documents = []
        st.error(f"Could not load documents: {exc.message}")

    try:
        sessions = fetch_sessions()
    except ApiError:
        sessions = []

    sync_chat_scope(documents)

    settings = render_sidebar(documents, config, providers, health, sessions)

    if st.session_state.sidebar_page != "chat":
        render_sidebar_page(
            st.session_state.sidebar_page, documents, sessions, config
        )
        return

    if st.session_state.tool_mode != "chat":
        render_tool_page(st.session_state.tool_mode, documents, providers)
        return

    ready_documents = [doc for doc in documents if doc.get("status") == "ready"]
    has_provider = bool((providers or {}).get("available_llm_providers"))

    if not has_provider:
        st.warning(
            "No AI provider is configured. Add an API key to the backend `.env` and restart."
        )

    if not st.session_state.messages:
        if not ready_documents:
            st.markdown(
                """
                <div class="welcome">
                  <div class="welcome-mark">D</div>
                  <h1>Attach a document to get started</h1>
                  <p>Click the + button in the chat bar, attach a PDF, DOCX, TXT, or CSV
                     file, and ask anything. DocuMind indexes it and cites exact pages.</p>
                  <div class="welcome-steps">
                    <div class="welcome-step"><b>1</b> Attach a PDF, DOCX, TXT, or CSV with the + button</div>
                    <div class="welcome-step"><b>2</b> Type a question and press send</div>
                    <div class="welcome-step"><b>3</b> Get a grounded answer with citations</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="welcome">
                  <div class="welcome-mark">D</div>
                  <h1>How can I help with your documents?</h1>
                  <p>Ask a question and get a direct answer grounded in your files,
                     with citations you can verify.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            suggestions = [
                ("📄", "Summarize the key points", "Summarize the key points of the uploaded documents."),
                ("🔎", "Find important policies", "What are the most important requirements or policies described?"),
                ("📊", "Extract key figures", "What dates, names, figures, or steps are mentioned?"),
                ("🧩", "Compare the documents", "Compare how the uploaded documents treat the same topic."),
            ]
            st.markdown(
                '<div class="suggestions-label" style="max-width:640px;margin:1.5rem auto 0.5rem;">'
                "Try asking</div>",
                unsafe_allow_html=True,
            )
            with st.container(key="suggestions"):
                for row_start in range(0, len(suggestions), 2):
                    columns = st.columns(2, gap="small")
                    for offset, (icon, label, prompt_text) in enumerate(
                        suggestions[row_start : row_start + 2]
                    ):
                        if columns[offset].button(
                            f"{icon}  {label}",
                            key=f"suggestion-{row_start + offset}",
                            use_container_width=True,
                        ):
                            st.session_state.pending_prompt = prompt_text
                            st.rerun()

    for message in st.session_state.messages:
        render_message(message)

    render_chat_scope()

    if not has_provider:
        placeholder = "Configure an AI provider to start chatting…"
    elif not ready_documents:
        placeholder = "Attach a PDF, DOCX, TXT, or CSV, then ask anything…"
    else:
        placeholder = "Ask anything about your documents…"

    chat_value = st.chat_input(
        placeholder,
        accept_file="multiple",
        file_type=["pdf", "docx", "txt", "csv"],
        max_upload_size=int(settings["max_upload_mb"]) * 1024 * 1024,
        disabled=not has_provider,
    )
    prompt = ""
    files: list[Any] = []
    if chat_value is not None:
        prompt = str(getattr(chat_value, "text", "") or "")
        files = list(getattr(chat_value, "files", None) or [])
    if st.session_state.pending_prompt:
        prompt = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
    if prompt or files:
        handle_prompt(prompt, settings, documents, files)


if __name__ == "__main__":
    main()
