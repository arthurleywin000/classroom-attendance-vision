# Vision-Based Automated Classroom Attendance System Using an Overhead Camera

A prototype for quality-aware, session-based classroom attendance from video. **This is work in progress: it has not yet been evaluated on real classroom data.**

## Current status

| Part | State |
|---|---|
| Person detection (YOLO11n) and tracking (ByteTrack) | Implemented |
| Face detection and embeddings (InsightFace `buffalo_l`) | Implemented |
| Hybrid pipeline with configurable recognition stride and identity expiry | Implemented (`vision/hybrid_stride_pipeline.py`) |
| Embedding search (PostgreSQL + pgvector), observation persistence, attendance estimation | Implemented |
| FastAPI backend: students, classrooms, cameras, sessions, reviews, attendance | Implemented; authentication is not yet added |
| React dashboard | Starter page showing API status only |
| Face image quality scoring, AdaFace comparison | Planned |
| Accuracy, FAR/FRR, ID switches and attendance error on real video | Not yet measured |

## CPU benchmark

No GPU, 18 logical cores, 15.6 GB RAM. Input: 15 frames (1280x720) made from one still image with two faces and a two-frame blank gap. This is a speed smoke test, **not** a measure of recognition accuracy.

| Hybrid configuration | Time per frame | FPS |
|---|---|---|
| Earlier run: all five face modules, default threads (shorter sequence) | 10,405 ms | 0.10 |
| Recognition every frame | 1,442 ms | 0.69 |
| Every 5th frame | 587 ms | 1.71 |
| Every 10th frame (default choice) | 391 ms | 2.56 |
| Every 15th frame | 222 ms | 4.51 |

The gains come from loading only the detection and recognition modules, limiting inference threads and running recognition on a stride. Details: [`docs/final_vision_architecture_evaluation.md`](docs/final_vision_architecture_evaluation.md).

## 1. Project Introduction

- **Prototype input:** Overhead/smartphone camera streaming to a processing laptop; modular adapters allow scaling to multiple fixed cameras later.
- **Computer vision pipeline (target design):** Person/body detection, face detection (SCRFD/InsightFace), face alignment, FIQA quality scoring, ArcFace baseline (with AdaFace comparison), and temporary within-session tracking (ByteTrack or DeepSORT).
- **Decisioning & safety:** Associate face observations with person tracks, fuse quality-weighted facial evidence over time, reject open-set unknowns, estimate session-level presence, and route ambiguous cases to a teacher review queue.

### Core Implementation Rules
1. A `tracker_local_id` is a temporary within-session track identifier, **not a student identity**.
2. Assign a student only when facial evidence passes quality and open-set decision checks.
3. Do not force ambiguous or unknown observations into a student record; route them to teacher review.
4. Aggregate evidence over a session before finalizing attendance — never equate a single recognition event with attendance.
5. Template enrollment/updates must be reviewed, versioned, and audited (`template_audit`).
6. Do not deploy biometric processing without institutional approval, informed notice/consent, access controls, and retention/deletion policies.

## 2. Technology Stack

- **Backend:** Python 3.10+ (verified on Python 3.13.2), FastAPI, Uvicorn, Pydantic / `pydantic-settings`, SQLAlchemy 2, Alembic, `psycopg[binary]`, `pgvector`, `pytest`, `httpx`
- **Computer Vision (CPU-compatible baseline):** OpenCV (`opencv-python`), InsightFace, ONNX Runtime (`onnxruntime`), NumPy; PyTorch (CPU build) and model-specific packages are optional and documented separately in [`vision/requirements-optional.txt`](vision/requirements-optional.txt)
- **Database:** PostgreSQL 16+ + `pgvector` extension with HNSW cosine indexing (`ix_face_embeddings_embedding_hnsw`)
- **Frontend:** React 18, Vite 5, JavaScript (`JSX`)
- **Infrastructure:** Docker, Docker Compose, Git

## 3. Project Directory Structure

```text
Capstone/
├── .env.example                 # Root environment variable template
├── .gitignore                   # Git ignore rules for Python, Node, and local secrets
├── docker-compose.yml           # PostgreSQL 16 + pgvector service definition
├── requirements.txt             # Combined CPU-compatible backend + base vision dependencies
├── README.md                    # Project setup and developer guide
├── backend/
│   ├── alembic.ini              # Alembic migration configuration
│   ├── alembic/
│   │   ├── env.py               # Alembic runtime environment (reads .env credentials)
│   │   └── versions/
│   │       └── 20261208_0001_initial_schema.py  # Initial 7-table + pgvector HNSW migration
│   ├── pytest.ini               # Pytest configuration (pythonpath = .)
│   ├── requirements.txt         # Backend API, SQLAlchemy, Alembic & DB dependencies
│   ├── app/
│   │   ├── main.py              # FastAPI app entrypoint and CORS setup
│   │   ├── schemas.py           # Pydantic request/response models
│   │   ├── settings.py          # Environment-backed application & vector settings
│   │   ├── db/
│   │   │   ├── base.py          # DeclarativeBase and constraint naming convention
│   │   │   ├── models.py        # 7 normalized SQLAlchemy ORM models
│   │   │   ├── session.py       # Pooled Engine, get_db(), session_scope(), health check
│   │   │   └── vector_search.py # pgvector cosine distance (<=>) search helper
│   │   └── routers/
│   │       ├── health.py        # GET /api/health and GET /api/health/db
│   │       ├── students.py      # PostgreSQL-backed Student CRUD & soft-delete endpoints
│   │       ├── sessions.py      # Session endpoints (PostgreSQL-backed)
│   │       └── attendance.py    # Attendance records endpoint
│   └── tests/
│       ├── test_database_schema.py # ORM, DDL, HNSW index, cosine query & settings tests
│       ├── test_db_integration.py  # Live PostgreSQL + pgvector integration tests
│       ├── test_health.py       # API health smoke test
│       ├── test_settings.py     # Settings CORS parsing tests
│       └── test_students_api.py # Rollback-isolated Student CRUD API tests
├── database/
│   └── init.sql                 # Enables pgvector on first Docker container startup
├── docs/
│   ├── architecture.md          # End-to-end architecture diagram and service boundaries
│   ├── database_architecture.md # Normalized ER diagram, pgvector & HNSW design
│   ├── decisions.md             # Initial engineering decisions
│   └── evaluation.md            # Evaluation metrics and experimental comparisons
├── frontend/
│   ├── .env.example             # Frontend Vite environment template
│   ├── index.html               # HTML shell
│   ├── package.json             # React + Vite dependencies and scripts
│   ├── vite.config.js           # Vite configuration
│   └── src/
│       ├── main.jsx             # Starter teacher dashboard UI
│       └── styles.css           # Dashboard styling
└── vision/
    ├── README.md                # Vision module boundaries and pipeline sequence
    ├── interfaces.py            # Protocol interfaces and FaceObservation dataclass
    ├── requirements.txt         # Base CPU computer vision dependencies
    └── requirements-optional.txt# Notes on optional PyTorch / detector / tracker packages
```

## 4. Prerequisites

- **Python:** 3.10 or newer (verified with Python 3.13.2)
- **Node.js & npm:** Node.js 20+ (verified with Node v24.14.0 / npm 11.9.0)
- **Docker & Docker Compose:** Docker Desktop (or Docker Engine + Compose plugin) for running PostgreSQL + `pgvector`
- **Git:** 2.x+

## 5. Python Environment Setup

Create and activate a virtual environment inside `backend/.venv` (ignored by Git via `.gitignore`):

### Windows (PowerShell)
```powershell
python -m venv backend\.venv
.\backend\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** Use `pip install -r backend/requirements.txt` if you only want the backend API dependencies without OpenCV, InsightFace, and ONNX Runtime.
>
> **CPU vs. GPU / Optional ML Packages:** `requirements.txt` installs CPU-only `onnxruntime` and avoids large CUDA/PyTorch downloads by default. When you are ready to integrate PyTorch-based models (person detectors, AdaFace, FIQA), see [`vision/requirements-optional.txt`](vision/requirements-optional.txt).

### macOS / Linux
```bash
python3 -m venv backend/.venv
source backend/venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 6. Backend Startup Instructions

From the `backend/` directory (with `backend/.venv` activated):

```powershell
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Run backend tests:
```powershell
cd backend
# Run all unit and live PostgreSQL integration tests
pytest -v

# Run only Student Management API tests
pytest tests/test_students_api.py -v

# Run only unit/schema tests (no live DB required)
pytest -m "not integration" -v

# Run only live PostgreSQL + pgvector integration tests
pytest -m integration -v
```

Once running:
- Health check: `http://localhost:8000/api/health` (`200 OK` when API is running)
- Database health check: `http://localhost:8000/api/health/db` (`200 OK` with `{"status": "ok", "connected": true, "pgvector_enabled": true}` when PostgreSQL + `pgvector` are reachable; `503 Service Unavailable` otherwise)
- Interactive Swagger docs: `http://localhost:8000/docs`

### Classroom, Camera & Session API Endpoints
- **Classrooms** (`backend/app/routers/classrooms.py`):
  - `POST /api/classrooms` — Create classroom (`201 Created`, `409 Conflict` on duplicate `(building, classroom_name)`).
    ```json
    { "classroom_name": "LH-101", "building": "Main", "capacity": 60 }
    ```
  - `GET /api/classrooms?skip=0&limit=50&building=` — List classrooms.
  - `GET /api/classrooms/{classroom_id}` — Retrieve classroom (`404` if missing).
  - `PATCH /api/classrooms/{classroom_id}` — Partial update.
  - `DELETE /api/classrooms/{classroom_id}` — Delete only when no dependent cameras or sessions exist (`409` otherwise).
- **Cameras** (`backend/app/routers/cameras.py`):
  - `POST /api/cameras` — Register camera in an existing classroom (`404` if classroom missing, `409` on duplicate name in classroom).
    ```json
    { "classroom_id": "<uuid>", "camera_name": "Overhead-1", "camera_type": "overhead_rgb", "configuration": { "fps": 15 } }
    ```
  - `GET /api/cameras?classroom_id=&is_active=` — List cameras.
  - `GET /api/cameras/{camera_id}` / `PATCH /api/cameras/{camera_id}` — Retrieve or update camera.
  - `DELETE /api/cameras/{camera_id}` — Soft-delete (`is_active = false`, preserving historical observations).
- **Attendance Sessions** (`backend/app/routers/sessions.py`, PostgreSQL-backed):
  - `POST /api/sessions` — Create session linked to an existing classroom (`scheduled` or `active`).
    ```json
    { "classroom_id": "<uuid>", "subject_name": "Computer Vision", "instructor_name": "Dr. Rao", "session_status": "scheduled" }
    ```
  - `GET /api/sessions?classroom_id=&status=` — List sessions.
  - `GET /api/sessions/{session_id}` — Retrieve session (`404` if missing).
  - `PATCH /api/sessions/{session_id}` — Update metadata or transition status (`scheduled -> active | cancelled`, `active -> completed | cancelled`; completed/cancelled are terminal).
  - `POST /api/sessions/{session_id}/end` — End an `active` session (`completed` + sets `end_time`).

### Attendance Finalization & Manual Verification Endpoints
- `POST /api/sessions/{session_id}/finalize` — Idempotently aggregates `tracking_observations` using `TemporalAttendanceEstimator` and persists `attendance_records` + `manual_verification_requests` (no hard-coded institutional thresholds; never overwrites prior teacher decisions).
- `GET /api/attendance/{session_id}` — Returns persisted `attendance_records` for the session (`404` if missing).
- `GET /api/sessions/{session_id}/reviews?status=pending|confirmed|rejected` — Lists manual verification requests for the session.
- `PATCH /api/reviews/{review_id}` — Confirms or rejects a pending review (`409` on repeated/conflicting resolution). *Note: Authentication/RBAC is not yet implemented; `reviewer_id` is currently provided in the request payload.*

### Student Management API Endpoints
- `POST /api/students` — Register a new student (`201 Created`, `409 Conflict` on duplicate `registration_number` or `email`).
  ```json
  {
    "registration_number": "CS2026-001",
    "full_name": "Aarav Sharma",
    "email": "aarav.sharma@example.edu",
    "department": "AI & Data Science",
    "semester": 6,
    "is_active": true
  }
  ```
- `GET /api/students?skip=0&limit=50&search=&is_active=` — Paginated, deterministically ordered student list with optional name/registration search and active-status filter.
- `GET /api/students/{student_id}` — Retrieve a single student by UUID (`404 Not Found` if missing).
- `PATCH /api/students/{student_id}` — Partial profile update (`student_id` cannot be modified; `409 Conflict` on duplicate identifiers):
  ```json
  {
    "full_name": "Aarav K. Sharma",
    "semester": 7
  }
  ```
- `DELETE /api/students/{student_id}` — Soft-delete only (sets `is_active = false` and preserves the database record).

## 7. Frontend Startup Instructions

From the `frontend/` directory:

```powershell
cd frontend
npm install
npm run dev
```

To create a production build:
```powershell
cd frontend
npm run build
```

Once running in dev mode, open `http://localhost:5173`.

## 8. Docker Database Startup Instructions

1. Ensure Docker Desktop / Docker Engine is installed and running.
2. Create a local `.env` file from `.env.example` (and set a non-default `POSTGRES_PASSWORD` for shared or non-local environments).
3. Start the PostgreSQL + `pgvector` container:
   ```powershell
   docker compose up -d db
   ```
4. Check container status and health:
   ```powershell
   docker compose ps
   ```
5. Verify the `vector` extension was initialized from [`database/init.sql`](database/init.sql), then apply Alembic migrations:
   ```powershell
   docker compose exec db psql -U attendance_user -d attendance_db -c "\dx"
   cd backend
   .\.venv\Scripts\Activate.ps1
   alembic upgrade head
   cd ..
   docker compose exec db psql -U attendance_user -d attendance_db -c "\dt"
   docker compose exec db psql -U attendance_user -d attendance_db -c "\di ix_face_embeddings_embedding_hnsw"
   ```
6. To stop without deleting data (persisted in the `attendance_pgdata` named volume):
   ```powershell
   docker compose stop db
   ```

## 9. Database Architecture, Migrations & pgvector

See [`docs/database_architecture.md`](docs/database_architecture.md) for the full Mermaid ER diagram and design rationale.

### Normalized Tables & Entity Relationships
- `classrooms` (1) → `cameras` (N): Each physical classroom holds one or more overhead/stream cameras (`configuration` JSONB, no raw video stored).
- `classrooms` (1) → `attendance_sessions` (N): Lecture sessions scheduled in a classroom.
- `students` (1) → `face_embeddings` (N): Enrolled facial feature vectors (metadata + vector only; no raw facial photos stored).
- `attendance_sessions` (1) + `cameras` (1) → `tracking_observations` (N): Within-session temporary tracker observations (`track_id`), with nullable `student_id` so unresolved/unknown faces stay unlinked.
- `attendance_sessions` (1) + `students` (1) → `attendance_records` (N): Unique `(session_id, student_id)` session presence summary (`first_seen`, `last_seen`, `presence_duration`, `attendance_status`, `verification_status`).

### Database Setup (Local PostgreSQL vs. Docker)
- **Docker (recommended):** `pgvector/pgvector:pg16` comes with PostgreSQL 16 and `pgvector` preinstalled. If local PostgreSQL already occupies port `5432`, configure `POSTGRES_PORT=5433` and `DATABASE_URL=postgresql+psycopg://attendance_user:<password>@localhost:5433/attendance_db` in `.env`.
- **Verifying database connectivity:** Start the backend and check `GET http://localhost:8000/api/health/db`, or inspect the running container directly with `docker compose exec db psql -U attendance_user -d attendance_db -c "SELECT version();"`.
- **Local PostgreSQL 18 (`C:\Program Files\PostgreSQL\18`):** Requires installing the matching `pgvector` binary (`vector.dll`, `vector.control`, and SQL scripts) into PostgreSQL 18 and creating the target database/role (`attendance_db` / `attendance_user`) before running `alembic upgrade head`.

### Alembic Migration Commands
Run from `backend/` with `backend/.venv` activated and `.env` configured:
```powershell
# Apply all migrations (creates extension, 7 tables, constraints, and HNSW index)
alembic upgrade head

# Check current revision and history
alembic current
alembic history

# Roll back the initial migration safely
alembic downgrade -1

# Preview SQL offline without connecting to a database
alembic upgrade head --sql
```

### pgvector Configuration & Vector Similarity Search
- **Embedding dimension:** Controlled by `EMBEDDING_DIMENSION` (default `512` for InsightFace ArcFace `buffalo_l`). Update `.env` and generate a new migration before changing dimensions in an existing database.
- **Cosine distance (`<=>`) & HNSW:**
  - `face_embeddings.embedding` is indexed with `USING hnsw (embedding vector_cosine_ops)` (`m=16`, `ef_construction=64` by default).
  - Querying via [`backend/app/db/vector_search.py`](backend/app/db/vector_search.py) sets `SET LOCAL hnsw.ef_search = 40` and orders by `FaceEmbedding.embedding.cosine_distance(query_embedding)` (`<=>`).
  - Cosine distance ranges from `0` (identical direction) to `2` (opposite direction). For $L_2$-normalized embeddings, `cosine_similarity = 1 - cosine_distance`.

## 10. Environment Configuration

Copy the template files before starting services locally:

```powershell
Copy-Item .env.example .env
Copy-Item frontend\.env.example frontend\.env
```

Key root `.env` variables:
- `POSTGRES_HOST`: PostgreSQL host (`localhost`)
- `POSTGRES_PORT`: Host port mapped to PostgreSQL (`5432`)
- `POSTGRES_DB`: Database name (`attendance_db`)
- `POSTGRES_USER`: PostgreSQL user (`attendance_user`)
- `POSTGRES_PASSWORD`: PostgreSQL password (replace `change_me_locally` outside local dev; never commit `.env`)
- `DATABASE_URL`: SQLAlchemy connection string (`postgresql+psycopg://<user>:<password>@<host>:<port>/<db>`)
- `EMBEDDING_DIMENSION`: Vector dimension for `face_embeddings.embedding` (default `512`)
- `HNSW_M`, `HNSW_EF_CONSTRUCTION`, `HNSW_EF_SEARCH`: HNSW index build and query recall parameters
- `CORS_ORIGINS`: Comma-separated list or JSON array of allowed frontend origins (e.g., `http://localhost:5173`)
- `API_BASE_URL`: Backend base URL (`http://localhost:8000`)

Key `frontend/.env` variable:
- `VITE_API_BASE_URL`: Backend API URL consumed by Vite (`http://localhost:8000`)

## 11. Troubleshooting

- **PowerShell blocks `.venv\Scripts\Activate.ps1`:**
  Run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` or invoke the venv Python directly (`.\backend\.venv\Scripts\python.exe -m uvicorn ...`).
- **`docker` command not recognized:**
  Install Docker Desktop for Windows (with WSL 2 backend enabled) and restart your terminal so `docker` is on `PATH`.
- **Port `5432` already in use (e.g., local PostgreSQL installed on the host):**
  Change `POSTGRES_PORT=5433` in `.env` and update the port in `DATABASE_URL` accordingly (`@localhost:5433/attendance_db`).
- **`extension "vector" is not available`:**
  The PostgreSQL server does not have `pgvector` installed. Either run the Docker `pgvector/pgvector:pg16` container or install `pgvector` compiled for your exact PostgreSQL major version.
- **`Database credentials are not configured` (`RuntimeError`):**
  Ensure `.env` exists and sets either `DATABASE_URL` or `POSTGRES_USER`, `POSTGRES_PASSWORD`, and `POSTGRES_DB`.
- **`CORS_ORIGINS` validation error in FastAPI:**
  `backend/app/settings.py` accepts both comma-separated URLs (`http://localhost:5173,http://127.0.0.1:5173`) and JSON arrays (`["http://localhost:5173"]`).
- **Frontend shows `API unavailable`:**
  Confirm the backend is running on port `8000`, `VITE_API_BASE_URL` in `frontend/.env` matches the backend URL, and `CORS_ORIGINS` includes the Vite dev server origin (`http://localhost:5173`).
- **Large ML dependency or build errors on Python 3.13:**
  Stick to `requirements.txt` for CPU-compatible wheels (`numpy`, `opencv-python`, `onnxruntime`, `insightface`). Do not install CUDA PyTorch or source-only trackers until needed and tested on your target Python version.

## Next steps
1. Enrol a few consenting volunteers and calibrate the similarity threshold and recognition stride.
2. Test on a pilot overhead classroom clip and measure recognition, tracking and attendance errors.
3. Add face quality scoring and compare ArcFace with AdaFace.
4. Complete the dashboard and add authentication and an audit trail.

See [`docs/`](docs/) for architecture, decision records, and evaluation plans.
