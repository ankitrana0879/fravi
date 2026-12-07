# Fravi — Best-Angle & Vibe Studio

**Stop pausing 400 times for one fire screenshot.**
Drop any raw video clip (or click **Try Demo ⚡** for instant results) and let Fravi pull lossless/high-res frames, score poses, expressions, lighting, composition, jawline definition, and aesthetic vibes, then build a diverse curated album in seconds.

---

## Key Capabilities

- **One-Click Judge Demo & Telemetry**: Preloaded 45s studio showcase (`POST /api/demo/load`), results summary (`"we found 38 bangers from ur 45s video 🔥"`), and a toggleable **Stats Panel for Judges** showing extracted frames, analyzed frames, processing time, filters applied, and native resolution preservation.
- **Native-Resolution Extraction**: Dual-pass FFmpeg + FFprobe extraction (`fps` + I-frame keyframes), orientation detection (`vertical` / `horizontal` / `square`), automatic long-clip capping (`90s` default), corrupted/unsupported-media checks, and per-pixel header verification.
- **Quality & Deduplication**: Laplacian blur, motion blur, luminance/exposure balance, noise sigma, blockiness compression checks, and perceptual-hash (`pHash`) burst clustering.
- **Multi-Signal Pose, Face, Hand & Physique AI**:
  - 9 base pose classifiers (`standing`, `sitting`, `walking`, `side_profile`, `three_quarter`, `looking_away`, `looking_at_camera`, `over_the_shoulder`, `mirror_pose`) + 20 data-driven templates in `services/analysis/pose_library.json`.
  - 15 hand/arm gesture detectors (`peace_sign`, `chin_rest`, `flex_fist`, `pocket_chill`, `hair_tuck`, etc.).
  - Gym Fit & Upper-Body Angle classifiers with directional side-lighting contrast metrics.
  - Expression appeal, blink/mid-speech rejection, and body-positive angle/lighting jawline definition scoring (`0–100`).
- **Overall Fire Score (`0–100`) & Natural-Language Vibe Search**:
  - Configurable weighted Fire Score combining technical quality, composition (rule of thirds, headroom, centering, clutter), lighting, expression, pose confidence, pretrained LAION aesthetic predictor (`CLIP ViT-B-32`), and optional jawline contour.
  - Type plain-English vibes (`"main character energy"`, `"soft girl aesthetic"`, `"clean boy vibes"`, `"make my arms look defined"`) matched via CLIP text-image similarity + optional OpenAI vibe-to-weight translation.
- **Unified Album Engine & Pro Viewer**:
  - `POST /albums` & `POST /albums/{id}/regenerate` (instant cached regeneration, AND/OR matching, strictness slider, conflict detection, pose/time/embedding diversity clustering, auto-grouped sections, ZIP download, masonry grid, pinch-to-zoom, compare mode, `"why this pic slaps"` breakdown, and before/after video scrubbing).
- **Privacy & Guardrails**: Zero biometric templates persisted (`landmarks_468` stripped before saving JSON), `13+` age-gate consent, automatic 24h TTL purge + instant `DELETE /api/privacy/purge`, and non-judgmental angle/lighting phrasing.

---

## Architecture Diagram

```mermaid
flowchart LR
    subgraph Client ["Frontend (React 18 + Vite + TypeScript)"]
        UI["Landing / Try Demo / Upload / Processing / Summary / Filters / Album Viewer"]
        SSEClient["SSE EventSource + XHR Upload Progress + Polling Fallback"]
    end

    subgraph API ["Backend API (FastAPI + Python 3.12+)"]
        Routes["/api/demo · /api/videos · /api/jobs · /api/albums · /api/privacy · /api/health"]
        Queue["JobQueueManager (ThreadPool / Optional Celery+Redis)"]
        Retention["24h Retention Sweep + Instant Purge"]
    end

    subgraph Pipeline ["Modular Processing & AI Pipeline (services/)"]
        FFmpeg["FFmpeg / FFprobe Native Extractor (90s cap · orientation check)"]
        Tech["Technical Quality + pHash Clustering + 480px Thumbnails"]
        MP["MediaPipe Tasks: Face Mesh (468) + Pose (33) + Hands (21)"]
        CLIP["OpenCLIP ViT-B-32 + LAION Aesthetic Linear Head"]
        Scorer["Composition/Lighting + Fire Score + Album Diversity Clustering"]
    end

    subgraph Storage ["Ephemeral Local Volume (FRAVI_STORAGE_DIR)"]
        Disk["uploads/ · jobs/ · frames/ · albums/ (24h auto-delete)"]
    end

    UI <-->|"REST + ZIP + Original Media"| Routes
    SSEClient <--|"live progress & batch frames"| Routes
    Routes --> Queue
    Queue --> FFmpeg --> Tech --> MP --> CLIP --> Scorer
    Scorer --> Disk
    Routes --> Retention --> Disk
```

---

## Project Structure

```text
Fravi/
├── backend/
│   ├── Dockerfile              # Python 3.12 + FFmpeg + OpenCV/MediaPipe runtime
│   ├── requirements.txt
│   ├── app/
│   │   ├── config.py           # Env-driven storage, upload limits, retention & CORS
│   │   ├── main.py             # FastAPI app, lifespan retention sweep, routers
│   │   ├── schemas.py          # Pydantic request/response contracts
│   │   └── routes/             # health, upload, extract, albums, privacy, demo
│   └── tests/                  # Unit, integration, edge-case, privacy, demo & E2E tests
├── frontend/
│   ├── Dockerfile              # Multi-stage Node 20 build -> Nginx SPA + /api proxy
│   ├── nginx.conf              # 512MB upload limit + unbuffered SSE proxy
│   └── src/
│       ├── api/client.ts       # Typed client supporting VITE_API_BASE_URL
│       └── components/         # Landing, Upload, Processing, Summary, Filters, Album, Viewer, Privacy, JudgeStatsPanel
├── services/
│   ├── extraction/             # FFmpeg/FFprobe native extractor & orientation/trim helpers
│   ├── analysis/               # MediaPipe Face/Pose/Hands, pose library & angle classifiers
│   ├── scoring/                # Technical quality, composition, LAION CLIP, jawline, vibe search, album clustering
│   ├── demo/                   # Cached 45s demo studio clip & instant showcase generator
│   ├── queue/                  # Background job execution, SSE pub/sub, cancel & retry
│   └── privacy/                # Biometric template stripping, policy & 24h TTL purge
├── docker-compose.yml          # One-command full-stack container startup
├── vercel.json                 # Vercel frontend SPA configuration
├── render.yaml                 # Render Docker web service + persistent disk blueprint
├── railway.toml                # Railway Docker build & healthcheck configuration
└── .env.example                # Environment variable template
```

---

## Setup Instructions

### Option 1: One-Command Startup with Docker Compose (Recommended)

Ensure [Docker Desktop](https://www.docker.com/products/docker-desktop/) (with Compose v2) is running, then from the repository root:

```bash
cp .env.example .env
docker compose up --build
```

- **Frontend UI**: [http://localhost:3000](http://localhost:3000) (Nginx serves the React SPA and proxies `/api/*` & SSE streams cleanly to `backend:8000`)
- **Backend API & Docs**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **Health Check**: [http://localhost:8000/api/health](http://localhost:8000/api/health)

Stop and clean containers:

```bash
docker compose down
```

### Option 2: Local Development (Without Docker)

#### Prerequisites
- Python 3.12 (matches `backend/Dockerfile`; `.vscode/settings.json` points to `backend/.venv/Scripts/python.exe`)
- Node.js 20+
- **FFmpeg & FFprobe** available on `PATH` (e.g., Windows `winget install Gyan.FFmpeg`, macOS `brew install ffmpeg`, Ubuntu `sudo apt install ffmpeg`).

#### 1. Backend
```powershell
cd backend
py -3.12 -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

#### 2. Frontend
```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Vite automatically proxies `/api` and `/health` requests to `http://127.0.0.1:8000`.

---

## Running Tests & Production Build

Run the entire backend test suite (extraction unit tests, pose/hand/expression/gym-fit classifiers, scoring unit tests, privacy & edge-case tests, demo showcase, and full upload → album E2E flow):

```powershell
.\backend\.venv\Scripts\pytest backend\tests -v
```

Verify the strict TypeScript check and frontend production bundle:

```powershell
cd frontend
npm run build
```

---

## Cloud Deployment (Vercel Frontend + Render / Railway Backend)

Because this application runs a heavy native Python/FFmpeg/PyTorch vision pipeline alongside a static Vite React frontend, the recommended split cloud topology is:

1. **Backend -> Render or Railway (Docker runtime)**
   - **Render**: Import this repo using [render.yaml](file:///c:/Users/Shoolini/Desktop/Fravi/render.yaml) (mounts a persistent `/data/storage` disk, runs [backend/Dockerfile](file:///c:/Users/Shoolini/Desktop/Fravi/backend/Dockerfile), healthchecks `/api/health`).
   - **Railway**: Create a new service pointing to this repo root ([railway.toml](file:///c:/Users/Shoolini/Desktop/Fravi/railway.toml) builds [backend/Dockerfile](file:///c:/Users/Shoolini/Desktop/Fravi/backend/Dockerfile)) and attach a persistent volume at `/data/storage`.
   - Set environment variables:
     - `FRAVI_STORAGE_DIR=/data/storage`
     - `FRAVI_CORS_ORIGINS=https://<your-vercel-domain>.vercel.app` (or `FRAVI_CORS_ORIGIN_REGEX=https://.*\.vercel\.app`)
     - Optional: `OPENAI_API_KEY` for LLM-assisted custom vibe translation.
2. **Frontend -> Vercel**
   - Import the repo in Vercel using [vercel.json](file:///c:/Users/Shoolini/Desktop/Fravi/vercel.json) (`rootDirectory: frontend`, Vite framework).
   - Set build environment variable:
     - `VITE_API_BASE_URL=https://<your-backend-service-url>` (no trailing slash).
   - Redeploy Vercel after adding `VITE_API_BASE_URL` so the static bundle bakes in the backend API origin for REST, SSE, thumbnails, original downloads, and ZIP exports.

### Environment Variables Reference

| Variable | Default | Description |
| --- | --- | --- |
| `PORT` | `8000` | HTTP port bound by Uvicorn inside containers / PaaS |
| `FRAVI_STORAGE_DIR` | `./storage` | Root folder for `uploads/`, `jobs/`, `frames/`, `albums/`, and `demo_cache/` |
| `FRAVI_RETENTION_HOURS` | `24` | Auto-purge TTL for uploaded videos, extracted frames, jobs, and albums |
| `FRAVI_MAX_UPLOAD_MB` | `500` | Maximum video upload size in MiB |
| `FRAVI_MAX_DURATION_SECONDS` | `60.0` | Maximum video duration analyzed before auto-trimming |
| `FRAVI_MAX_FRAMES_PER_VIDEO` | `120` | Maximum extracted frames per video |
| `FRAVI_FFMPEG_THREADS` | `1` | FFmpeg worker thread limit per pass |
| `FRAVI_MAX_CONCURRENT_FFMPEG` | `1` | Maximum concurrent FFmpeg subprocesses |
| `FRAVI_LIGHTWEIGHT_MODE` | `1` | Low-RAM CPU mode (720p inference, batch size 1, skip CLIP) |
| `FRAVI_DEFAULT_SAMPLE_FPS` | `4.0` | Default frame sampling rate per second |
| `FRAVI_QUEUE_WORKERS` | `1` | Background extraction/analysis worker count |
| `FRAVI_CORS_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Comma-separated allowed browser origins |
| `FRAVI_CORS_ORIGIN_REGEX` | *(unset)* | Optional regex for dynamic preview origins (e.g., `https://.*\.vercel\.app`) |
| `OPENAI_API_KEY` | *(unset)* | Optional key enabling GPT vibe-to-weight translation alongside CLIP |
| `VITE_API_BASE_URL` | `""` | Frontend origin prefix for split-host deployments (e.g., Vercel -> Render/Railway) |

---

## Models & Credits

| Component / Asset | Model / Project | Source / Attribution |
| --- | --- | --- |
| Face Landmarks & Blendshapes | **MediaPipe Face Landmarker** (`face_landmarker.task`, 468 landmarks) | Google MediaPipe |
| Full-Body Skeleton | **MediaPipe Pose Landmarker Full** (`pose_landmarker_full.task`, 33 keypoints) | Google MediaPipe |
| Hand & Finger Geometry | **MediaPipe Hand Landmarker** (`hand_landmarker.task`, 21 landmarks/hand) | Google MediaPipe |
| Visual-Text Vibe Embeddings | **OpenCLIP `ViT-B-32`** (`openai` pretrained weights) | OpenCLIP / LAION / OpenAI |
| Pretrained Aesthetic Predictor | **LAION Aesthetic Predictor v2 Linear Head** (`sa_0_4_vit_b_32_linear.pth`) | LAION-AI (`aesthetic-predictor`) |
| Media Decoding & Frame Extraction | **FFmpeg & FFprobe** | FFmpeg Project |
| Computer Vision & Image Metrics | **OpenCV (`opencv-python-headless`), NumPy, PyTorch** | OpenCV / PyTorch Teams |
| API & UI Frameworks | **FastAPI, Pydantic v2, Uvicorn, React 18, TypeScript, Vite, Lucide Icons** | Open-Source Maintainers |
