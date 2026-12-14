# Deploying DocuMind on Streamlit Community Cloud

This guide is based on an inspection of the repository as it stands at commit
`1366461` (plus the deployment fixes described in section F). It states exactly
which file Streamlit Cloud must run, what to put in every field, and which
problems will break a hosted copy.

> **Status:** deployed and verified live.
> - UI: <https://documind-rag-assistant-alok.streamlit.app>
> - API: <https://documind-api-qdv4.onrender.com> (Render free Web Service)
>
> Uploading a document, asking a question, and receiving a cited answer were all
> confirmed on the live app. Earlier app URLs under `...-ipyrcw.streamlit.app`
> are stale and return "app does not exist".

---

## A. Exact main file path

```
frontend/streamlit_app.py
```

### How this was determined (not guessed)

| Check | Result |
| --- | --- |
| Files importing `streamlit` | **only** `frontend/streamlit_app.py` |
| `st.set_page_config(...)` | `frontend/streamlit_app.py` line 40 |
| `def main()` + `if __name__ == "__main__": main()` | `frontend/streamlit_app.py` lines 3686 and 3827 |
| Streamlit-related launcher | `run.py` starts `frontend/streamlit_app.py` with `streamlit run` for local use only |
| `backend/app/main.py` | FastAPI application (`FastAPI(...)`, routers, CORS) — **not** a Streamlit entry point |
| Frontend imports backend modules? | No. It talks to the API over HTTP with `requests` |

`frontend/streamlit_app.py` is the only file Streamlit can run. `run.py` is a
convenience launcher for your machine; Streamlit Cloud does not use it.

---

## B. Deployment configuration

| Field | Value |
| --- | --- |
| Repository | `alokshahi-code/documind-rag` |
| Branch | `main` |
| **Main file path** | **`frontend/streamlit_app.py`** |
| Python version (Advanced settings) | **3.12** |
| Requirements file | root `requirements.txt` (auto-detected; no field needed) |
| Secrets | `BACKEND_URL = "https://your-api-host"` (see D) |
| App URL | anything, e.g. `documind-rag` |

### The one hard constraint

Streamlit Community Cloud runs **only** the Streamlit script. It does not start
`backend/app/main.py`, so it cannot serve the API your UI calls.

```
Streamlit Cloud ──HTTPS──► FastAPI backend (some other host)
   (UI only)                  SQLite · ChromaDB · uploads · Gemini
```

Deploy the UI without a public backend and the app opens with:

```
Backend unavailable: Cannot reach the backend. Make sure it is running on http://127.0.0.1:8000
```

(or whatever `BACKEND_URL` holds). That is expected, not a Streamlit bug.

Backend hosting options:

- **Any Python host** — build `pip install -r requirements.txt`, start
  `uvicorn app.main:app --host 0.0.0.0 --port $PORT --app-dir backend`,
  set `GEMINI_API_KEY`.
- **Docker host** — the repo's `Dockerfile` + `start.sh` run the API and the UI
  in one container (see `DOCKER_DEPLOY.md`). In that case you do not need
  Streamlit Cloud at all: one URL serves everything.

Whichever you pick, confirm `https://<backend>/health` returns healthy JSON
before touching Streamlit Cloud.

---

## C. Is `requirements.txt` complete?

Yes, for the frontend. `frontend/streamlit_app.py` imports only:

- `streamlit` → pinned `streamlit==1.68.0`
- `requests` → pinned `requests==2.34.2`

Everything else it uses is the Python standard library (`html`, `json`, `os`,
`re`, `time`, `datetime`, `pathlib`, `typing`, `urllib.parse`).

The root `requirements.txt` also pins the backend stack (FastAPI, ChromaDB,
PyMuPDF, provider SDKs). Streamlit Community Cloud always installs the root
`requirements.txt`, so the UI build pulls in those packages too:

- It still works, but the first build takes several minutes and uses a few
  hundred MB.
- No dependency is missing: DOCX and CSV parsing in the backend use only the
  standard library (`zipfile` + `xml.etree`, `csv`), so no `python-docx` or
  `pandas` is required.

Do **not** try to point Streamlit Cloud at a different requirements file — it
does not support that. Rewriting the backend stack out of the root file would
break the local launcher and the Docker image.

---

## D. Environment variables and secrets

### Streamlit Cloud (UI)

One secret, in **App settings → Secrets**:

```toml
BACKEND_URL = "https://your-backend-host"
```

- No trailing slash is needed (it is stripped).
- Must be `http://` or `https://`, and must be reachable from **two** places:
  the Streamlit server (API calls) and the visitor's browser (the "Download
  original" links navigate straight to the backend).
- Never `127.0.0.1` or `localhost` — inside Streamlit Cloud that points at the
  Streamlit container itself, where no API is running.

The UI reads it with `_config_value("BACKEND_URL", ...)`: environment variable
first, then `st.secrets`. Locally you can keep using `.env` / the environment,
or create `.streamlit/secrets.toml` (git-ignored, template provided at
`.streamlit/secrets.toml.example`).

### Backend host (API)

Set these where the API runs — **not** in Streamlit Cloud:

| Variable | Required | Value |
| --- | --- | --- |
| `GEMINI_API_KEY` | yes (default provider) | your Google AI Studio key |
| `LLM_PROVIDER` | no | `gemini` (default) |
| `EMBEDDING_PROVIDER` | no | `gemini` (default) |
| `OPENAI_API_KEY` | only for OpenAI | your key |
| `ENVIRONMENT` | no | `production` |
| `CORS_ORIGINS` | no | `*` is fine; the UI calls the API server-side |
| `RATE_LIMIT_ENABLED` | no | `true` (default) |

Do not put `GEMINI_API_KEY` or `OPENAI_API_KEY` in Streamlit Cloud secrets. The
UI never reads them; they belong to the process that calls the model. (An empty
or missing key on the backend shows up as `/health` `degraded` and
`503 provider_not_configured`.)

---

## E. Deployment problems to expect

### E.1 OpenAI / Gemini keys

- Keys live on the backend only. A missing key does not crash the UI: the
  sidebar shows fewer ready components and the app warns that no provider is
  configured.
- The provider switcher in the sidebar lists what the backend reports as
  available. With only `GEMINI_API_KEY` set, OpenAI is unavailable — expected.
- Streaming answers can still be interrupted by provider outages (`503`) or by
  hosts that buffer long-lived connections. On a remote backend the sidebar's
  **Stream responses** toggle therefore defaults to off, and a stalled stream is
  retried automatically over the non-streaming endpoint, so a full answer with
  citations is still shown.

### E.2 ChromaDB persistence

- ChromaDB runs **embedded in the API process** and writes to
  `storage/chroma_db` (configurable with `CHROMA_PERSIST_DIRECTORY`).
- On Streamlit Cloud the frontend never touches Chroma — persistence is the
  backend host's problem.
- Free backends have ephemeral disks: vectors, SQLite chat history, and uploads
  reset on restart/redeploy. Re-upload documents after a restart. For
  persistence, mount a volume and point `SQLITE_PATH`,
  `CHROMA_PERSIST_DIRECTORY`, and `UPLOAD_DIRECTORY` at it.
- Changing the embedding model changes the vector space; existing documents are
  ignored until re-uploaded (by design).

### E.3 File uploads

- The UI accepts PDF, DOCX, TXT, CSV and sets `maxUploadSize = 20` MB in
  `.streamlit/config.toml`, matching the backend's 20 MB / 10 files limits.
- Files are stored on the **backend**, not in Streamlit Cloud. A 20 MB upload
  must survive the round trip: keep the backend's read timeout generous
  (the UI allows 300 s for uploads).
- Diskless free backends lose uploads on restart.

### E.4 Backend API URL

- Wrong value → "Backend unavailable", empty document list, no chat.
- Cold free hosts sleep. The UI now uses a `(10, 60)` second connect/read
  timeout, so a 30–60 s wake-up is tolerated instead of failing immediately.
- "Download original" is a browser link. If the backend URL is only reachable
  from the server (VPN, private network, `127.0.0.1`), downloads fail even
  though chat works.

### E.5 Local file paths

- `SIDEBAR_STATE_PATH` is `storage/sidebar_state.json` **inside the repo**. On
  Streamlit Cloud the filesystem is writable but ephemeral, so theme/compact
  preferences reset on redeploy.
- That file is also shared by all visitors of the app (there is no per-user
  storage), so one visitor's theme toggle can affect the default for the next
  one. It never affects correctness.
- Backend paths resolve against the API project root, so they are portable as
  long as the whole repository is deployed.

### E.6 Missing dependencies

None. Both UI dependencies are pinned in the root `requirements.txt`. Pin
**Python 3.12** in Advanced settings: the pins were verified on 3.14 locally and
support 3.11–3.13; 3.12 has the widest wheel coverage for `chromadb`,
`pymupdf`, and `onnxruntime`-style transitive packages.

### E.7 Public app, no authentication

- Anyone with the URL can upload, delete, and query documents on the shared
  backend, and spend your Gemini quota.
- Mitigations already in place: 120 requests/minute limiter, 20 MB/file,
  10 files/request. Do not upload confidential documents to a public demo.

---

## F. Changes made for this deployment

1. **`frontend/streamlit_app.py`**
   - Added `_config_value()`: reads an environment variable, then
     `st.secrets`, then a default.
   - `API_BASE` now comes from `_config_value("BACKEND_URL", "http://127.0.0.1:8000")`,
     so Streamlit Cloud secrets work without touching local behaviour.
   - Default request timeout is now `(10, 60)` seconds so sleeping free
     backends can wake up.
2. **`.streamlit/config.toml`** (new, repo root): Streamlit Cloud and
   `run.py --all` both start from the repo root, so this is the copy that
   actually applies there. Sets `maxUploadSize = 20`, headless mode, telemetry
   off, viewer toolbar. The older `frontend/.streamlit/config.toml` stays for
   runs started from inside `frontend/`.
3. **`.streamlit/secrets.toml.example`** (new): template for local secrets;
   `.streamlit/secrets.toml` is already git-ignored.
4. **Verification performed locally**
   - `py_compile` clean.
   - Streamlit health endpoint returns 200; app page renders.
   - `streamlit.testing.v1.AppTest` with **only** `BACKEND_URL` supplied as a
     secret (no environment variable): **0 exceptions**, sidebar rendered
     (13 elements), status line `Connected · 5 ready`, against a live local API.
   - The same run with no backend produced the expected graceful
     "Backend unavailable" stop, not a traceback.

No backend code, API shape, or UI layout was changed.

---

## G. Deployment steps

### G.1 Push the current code

The repository must contain the changes from section F. From the project root:

```powershell
git add -A
git commit -m "Add Streamlit Community Cloud deployment support"
git push origin main
```

### G.2 Make the backend publicly reachable

Deploy `backend/` to any host as described in B, set `GEMINI_API_KEY`, and open
`https://<backend>/health` until it reports healthy. Copy the base URL.

If you prefer one container for everything, follow `DOCKER_DEPLOY.md` instead
and skip Streamlit Cloud.

### G.3 Create the Streamlit app

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **Create app** → **Deploy a public app from GitHub**.
3. Fill in:

   | Field | Value |
   | --- | --- |
   | Repository | `alokshahi-code/documind-rag` |
   | Branch | `main` |
   | Main file path | `frontend/streamlit_app.py` |
   | App URL | e.g. `documind-rag` |

4. Open **Advanced settings**:
   - Python version: **3.12**
   - Secrets:

     ```toml
     BACKEND_URL = "https://your-backend-host"
     ```

5. **Deploy**. The first build installs the full root `requirements.txt`; expect
   several minutes.

### G.4 Watch the build logs

- `ModuleNotFoundError: streamlit` / `requests` → the root `requirements.txt`
  was not found (check it is committed at the repo root).
- `FileNotFoundError: ...frontend/streamlit_app.py` → the main file path is
  wrong (use exactly `frontend/streamlit_app.py`, no leading slash).
- Wheel/build errors for `chromadb` or `pymupdf` → confirm Python 3.12.
- `Backend unavailable` in the app → `BACKEND_URL` secret missing/wrong, backend
  asleep, or `/health` not public.

### G.5 Point the UI at the API

Edit **App settings → Secrets**, save, and let the app reboot after any backend
URL change. Secrets are applied on restart, not live.

### G.6 Verify the live app

Do not call the deployment successful until all of these pass **on the public
URL**:

- [ ] Sidebar visible, status pill reads `Connected · N ready`
- [ ] Upload a PDF from `samples/` (or your own) → document appears, status `ready`
- [ ] Ask "Summarize the key points" → streamed answer with page citations
- [ ] "Download original" downloads the file (proves browser-side reachability)
- [ ] Reload the page → chat history and documents still listed
- [ ] Theme/compact toggles work
- [ ] A 25 MB file is rejected cleanly (UI limit)

### G.7 Updating

Push to `main`; Streamlit Cloud redeploys automatically. After a backend
restart, re-upload documents (ephemeral storage) and reload the UI.

---

## H. What to enter in "Main file path"

```
frontend/streamlit_app.py
```

Nothing else. Not `run.py`, not `backend/app/main.py`, not
`frontend/streamlit_app.py` with a leading `/` or `./`.

---

## Quick reference

| Question | Answer |
| --- | --- |
| Main file path | `frontend/streamlit_app.py` |
| Python | 3.12 |
| Requirements | root `requirements.txt` (auto) |
| Streamlit secret | `BACKEND_URL` |
| Backend secret | `GEMINI_API_KEY` |
| Persistence on free hosts | none — data resets on restart |
| Public download links | need a browser-reachable backend URL |
