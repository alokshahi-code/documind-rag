# Deployment guide

This project has **two parts**:

| Part | What it is | Runs on |
| --- | --- | --- |
| `frontend/streamlit_app.py` | Streamlit UI | Streamlit Community Cloud |
| `backend/` | FastAPI API + SQLite + ChromaDB + uploads | Render (or another Python host) |

Streamlit Community Cloud runs **only the Streamlit process**. It cannot start
the FastAPI server, so the API is deployed as its own service and the UI talks
to it over HTTPS. The UI calls the API from Python (server side), so the browser
never needs direct CORS access.

---

## Part 1 — Push the project to GitHub

The folder is not a Git repository yet. Run these in the project root.

```powershell
git init
git add .
git commit -m "DocuMind: RAG document Q&A with sidebar workspace"

# Confirm secrets and runtime data are NOT staged.
git status --short
git ls-files | Select-String "^\.env$"   # should print nothing
```

`.env`, `.venv/`, and `storage/` are already ignored by `.gitignore`.

Create an **empty** repository on GitHub (no README, no .gitignore), then:

```powershell
git branch -M main
git remote add origin https://github.com/<your-user>/<your-repo>.git
git push -u origin main
```

If GitHub asks for a password, use a **Personal Access Token** (Settings →
Developer settings → Personal access tokens) as the password, or sign in with
Git Credential Manager.

> If `.env` ever shows up in `git ls-files`, remove it with
> `git rm --cached .env` and commit before pushing.

---

## Part 2 — Deploy the backend (Render)

1. Sign in at <https://render.com> and connect your GitHub account.
2. **New → Blueprint**, pick the repository. Render reads `render.yaml`
   automatically.
3. When prompted, set these secret values:
   - `GEMINI_API_KEY` — your Gemini API key.
   - `CORS_ORIGINS` — optional, e.g. `https://documind.streamlit.app`
     (you can add it after Part 3; leave blank to allow all).
4. Deploy. Wait for the health check to pass.
5. Copy the service URL, e.g. `https://documind-api.onrender.com`.
6. Open `https://documind-api.onrender.com/health` — you should see a healthy
   JSON response.

### Free plan vs persistent storage

`render.yaml` deploys on Render's **Free** plan. That gives you a working API
at no cost, but the filesystem is ephemeral:

- SQLite chat history, ChromaDB vectors, and uploaded files are **wiped** on
  every redeploy or restart.
- The service sleeps after ~15 minutes idle; the next request can take 30–60 s
  to wake it.
- 512 MB RAM — enough for this app's API calls, but not for local models.

To keep data, change `plan: free` to `plan: starter` in `render.yaml` and
uncomment the `disk:` block (`/var/data`) plus the three storage env vars that
point there. The app creates those folders automatically.

### Alternative hosts

The same command works anywhere that gives you a persistent disk and a `PORT`
environment variable:

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port $PORT --app-dir backend
```

Railway and Fly.io are good options if you prefer a volume-based host.

---

## Part 3 — Deploy the UI (Streamlit Community Cloud)

1. Go to <https://share.streamlit.io> and sign in with GitHub.
2. **Create app → Deploy a public app from GitHub**.
3. Fill in:
   - **Repository**: `<your-user>/<your-repo>`
   - **Branch**: `main`
   - **Main file path**: `frontend/streamlit_app.py`
   - **Advanced settings → Python version**: `3.12`
4. In **Advanced settings → Secrets**, add:

```toml
BACKEND_URL = "https://documind-api.onrender.com"
```

   Use the exact Render URL from Part 2, with `https://` and no trailing slash.

5. Click **Deploy**. The first build installs `requirements.txt`, which includes
   both UI and backend libraries, so it can take several minutes.

The frontend reads `BACKEND_URL` from environment variables first and from
Streamlit secrets second, so both local runs and Cloud work.

---

## Verify after deployment

1. Open the Streamlit URL. The sidebar should show **Connected · N ready**.
2. Upload a small PDF/DOCX/TXT/CSV file and ask a question.
3. Rename a conversation, then refresh — history should persist.

If the sidebar says **Disconnected**:

- Check `BACKEND_URL` in Streamlit secrets (exact URL, `https`, no trailing `/`).
- Open `<BACKEND_URL>/health` in a browser.
- On Render's free plan the service sleeps; the first request can take ~30 s.

---

## Limits to expect

- **Streamlit Cloud filesystem is ephemeral.** `storage/sidebar_state.json`
  (theme, compact mode, pinned/archived chats) resets when the app reboots.
  Chat history and documents live in the backend, so they are unaffected.
- **Backend free tiers sleep** and lose data without a disk. Use a disk/volume
  for anything you want to keep.
- **Uploads are capped by the backend** at 20 MB per file and 10 files per
  request, regardless of the host.
- **Do not commit `.env`.** Configure keys in the Render dashboard and app
  secrets on Streamlit Cloud.
