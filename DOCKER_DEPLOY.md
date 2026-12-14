# Deploy as one Docker container

`Dockerfile` + `start.sh` run **both** services in a single container:

```
Browser ──► Streamlit  0.0.0.0:7860   (public)
                │
                └──► FastAPI  127.0.0.1:8000   (internal, same container)
```

The Streamlit process calls the API over localhost, so you get **one URL** and
one deployment, with no CORS or HTTP-between-services setup.

---

## Option A — Hugging Face Spaces (free, recommended)

Hugging Face runs Docker Spaces free on CPU (2 vCPU / 16 GB) with no card.

### 1. Create the Space

1. Go to <https://huggingface.co/new-space>.
2. **Space name**: `documind-rag`
3. **SDK**: **Docker**
4. **Docker template**: **Blank**
5. **Hardware**: **CPU basic · 2 vCPU · 16 GB · FREE**
6. **Visibility**: Public (private Spaces may need a paid plan)
7. Click **Create Space**.

Hugging Face creates the Space with a `README.md` containing the required
`sdk: docker` and `app_port: 7860` metadata. **Keep that README** — the sync
script below leaves it untouched.

### 2. Create an access token

1. Open <https://huggingface.co/settings/tokens>.
2. **New token** → Role **Write** → copy it.

### 3. Push this project into the Space

From the project root:

```powershell
.\scripts\deploy_hf_space.ps1 -SpaceUrl https://huggingface.co/spaces/<your-user>/documind-rag
```

When Git asks for credentials:

- **Username**: your Hugging Face username
- **Password**: the access token (not your account password)

The script copies the project (skipping `.env`, `.venv`, `storage/`, and
`README.md`), commits, and pushes. Hugging Face starts building automatically.

### 4. Add the Gemini key

In the Space page → **Settings** → **Variables and secrets**:

| Type | Name | Value |
| --- | --- | --- |
| Secret | `GEMINI_API_KEY` | your key |
| Variable | `LLM_PROVIDER` | `gemini` |
| Variable | `EMBEDDING_PROVIDER` | `gemini` |

Saving restarts the Space. Watch **Logs** until you see the Streamlit URL.
Then open the Space — the sidebar should show **Connected · N ready**.

### Updating later

After changing code, commit and push to GitHub, then re-run the sync script:

```powershell
.\scripts\deploy_hf_space.ps1 -SpaceUrl https://huggingface.co/spaces/<your-user>/documind-rag
```

---

## Option B — Railway

Railway deploys the same Dockerfile straight from GitHub.

1. <https://railway.app> → **New Project** → **Deploy from GitHub repo** →
   select `alokshahi-code/documind-rag`.
2. Railway detects the `Dockerfile` and builds it.
3. **Variables** → add `GEMINI_API_KEY` (and optionally `LLM_PROVIDER=gemini`,
   `EMBEDDING_PROVIDER=gemini`).
4. **Settings → Networking → Generate Domain**.
5. Open the generated URL.

Railway sets `PORT` automatically; `start.sh` binds Streamlit to it while the
API stays on internal port 8000. Railway's free trial credit is limited, then
the Hobby plan is paid.

---

## Test locally with Docker (optional)

```powershell
docker build -t documind .
docker run --rm -p 7860:7860 -e GEMINI_API_KEY="your-key" documind
```

Open <http://localhost:7860>.

---

## Limits to know

- **Ephemeral storage.** On HF free and Railway without a volume, uploads,
  SQLite chat history, and ChromaDB vectors reset when the container restarts
  or rebuilds. The demo still works; re-upload files after a restart.
- **Sleep.** Free HF Spaces pause after ~48 h idle and wake on the next visit.
- **Public demo = public key usage.** Anyone with the URL can ask questions and
  consume your Gemini quota. The API keeps its rate limiting (120 req/min) and
  the backend caps uploads at 20 MB per file.
- **First build is slow** (several minutes) because it installs all Python
  packages.
