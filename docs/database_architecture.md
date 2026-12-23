# Database Architecture and pgvector Design

## 1. Entity-Relationship Diagram

```mermaid
erDiagram
    classrooms {
        uuid classroom_id PK
        varchar classroom_name
        varchar building
        integer capacity
        timestamptz created_at
    }

    cameras {
        uuid camera_id PK
        uuid classroom_id FK
        varchar camera_name
        varchar camera_type
        jsonb configuration
        boolean is_active
    }

    attendance_sessions {
        uuid session_id PK
        uuid classroom_id FK
        varchar subject_name
        varchar instructor_name
        timestamptz start_time
        timestamptz end_time
        varchar session_status
    }

    students {
        uuid student_id PK
        varchar registration_number UK
        varchar full_name
        varchar email UK
        varchar department
        smallint semester
        boolean is_active
        timestamptz created_at
    }

    face_embeddings {
        uuid embedding_id PK
        uuid student_id FK
        vector_512 embedding
        varchar model_name
        varchar model_version
        real quality_score
        timestamptz created_at
    }

    tracking_observations {
        uuid observation_id PK
        uuid session_id FK
        uuid camera_id FK
        varchar track_id
        uuid student_id FK
        real confidence_score
        timestamptz observation_timestamp
        varchar recognition_status
    }

    attendance_records {
        uuid attendance_id PK
        uuid session_id FK
        uuid student_id FK
        timestamptz first_seen
        timestamptz last_seen
        interval presence_duration
        varchar attendance_status
        real confidence_score
        varchar verification_status
        timestamptz created_at
    }

    classrooms ||--o{ cameras : "houses"
    classrooms ||--o{ attendance_sessions : "hosts"
    students ||--o{ face_embeddings : "enrolled with"
    students ||--o{ tracking_observations : "candidate match"
    students ||--o{ attendance_records : "recorded in"
    attendance_sessions ||--o{ tracking_observations : "captures"
    attendance_sessions ||--o{ attendance_records : "summarizes"
    attendance_sessions ||--o{ manual_verification_requests : "flags for review"
    students ||--o{ manual_verification_requests : "candidate for review"
    cameras ||--o{ tracking_observations : "produces"
```

### Additional Table (Migration `20261221_0002`)
- **`manual_verification_requests`** (`request_id` PK, `session_id` FK `ON DELETE CASCADE`, nullable `student_id` FK `ON DELETE SET NULL`, `track_ids` JSONB, `approx_position` JSONB, `first_seen_at`, `last_seen_at`, `observed_duration` `INTERVAL`, `reason`, `recognition_status`, `teacher_verification_status`, `evidence_refs` JSONB, `reviewer_id` `VARCHAR(120)`, `reviewed_at`, `created_at`, `updated_at`).
- Partial unique index `uq_mvr_pending_session_student` prevents duplicate pending reviews for the same `(session_id, student_id)`.
- **Auth limitation:** No user/authentication model exists yet; `reviewer_id` stores a plain identifier string rather than a user FK.

### Additional Column (Migration `20261221_0003`)
- **`tracking_observations.metadata`** (`JSONB NOT NULL DEFAULT '{}'::jsonb`, mapped as `TrackingObservation.obs_metadata` in SQLAlchemy to avoid collision with `Base.metadata`). Stores structured vision metadata: `association_status`, `bbox_xyxy`, `frame_width`, `frame_height`, `identity_similarity`, `evidence_ref`, and `track_metadata` (keeping raw cosine similarity strictly separate from `confidence_score`).

## 2. Relational Design Principles

- **Metadata and embeddings only:** Raw facial photographs and full lecture video streams are deliberately excluded from PostgreSQL to protect student privacy and keep vector/relational storage lean.
- **Track continuity vs. student identity:** `tracking_observations.track_id` is a temporary within-session tracker ID (e.g., from ByteTrack/DeepSORT). `tracking_observations.student_id` is nullable (`ON DELETE SET NULL`) so unresolved, low-quality, or unknown observations never force an invalid student link.
- **Referential integrity & cascades:**
  - Deleting a `classroom` with dependent `cameras` or `attendance_sessions` is blocked (`ON DELETE RESTRICT`).
  - Deleting a `camera` referenced by `tracking_observations` is blocked (`ON DELETE RESTRICT`).
  - Deleting a `student` cascades to `face_embeddings` and `attendance_records`, and nulls `tracking_observations.student_id`.
  - Deleting an `attendance_session` cascades to `tracking_observations` and `attendance_records`.
- **One attendance record per student per session:** Enforced via `UNIQUE (session_id, student_id)` on `attendance_records`.
- **Check constraints:** Enforce positive classroom capacity, valid semester bounds (`1..16`), `end_time >= start_time`, `last_seen >= first_seen`, non-negative `presence_duration`, normalized `[0.0, 1.0]` scores (`quality_score`, `confidence_score`), and enumerated statuses.

## 3. pgvector & HNSW Configuration

- **Extension:** `CREATE EXTENSION IF NOT EXISTS vector;`
- **Vector dimension (`EMBEDDING_DIMENSION`, default `512`):**
  - Default `512` matches standard InsightFace ArcFace (`buffalo_l`) embeddings.
  - Because candidate models (e.g., AdaFace variants or custom backbones) may output different vector sizes, the dimension is configurable via `EMBEDDING_DIMENSION` in `.env` and [backend/app/settings.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/settings.py). Changing the dimension after table creation requires a dedicated Alembic migration and re-enrolling embeddings.
- **Distance metric & operator:**
  - Uses **cosine distance** (`<=>` in SQL / `FaceEmbedding.embedding.cosine_distance(...)` in SQLAlchemy), paired with the `vector_cosine_ops` operator class.
  - Cosine distance is defined as $d_{\text{cos}}(\mathbf{u}, \mathbf{v}) = 1 - \frac{\mathbf{u} \cdot \mathbf{v}}{\|\mathbf{u}\|\|\mathbf{v}\|}$. For $L_2$-normalized face embeddings, cosine similarity is $1 - d_{\text{cos}}(\mathbf{u}, \mathbf{v})$.
- **HNSW index (`ix_face_embeddings_embedding_hnsw`):**
  - Created as:
    ```sql
    CREATE INDEX ix_face_embeddings_embedding_hnsw
    ON face_embeddings
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
    ```
  - Parameters (configurable via `.env`):
    - `HNSW_M=16`: maximum bi-directional links per node in the graph.
    - `HNSW_EF_CONSTRUCTION=64`: dynamic candidate list size during index build.
    - `HNSW_EF_SEARCH=40`: transaction-local query candidate list size (`SET LOCAL hnsw.ef_search = ...`) applied in [backend/app/db/vector_search.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/db/vector_search.py).

## 4. SQLAlchemy & Alembic Integration

- **Connection pooling:** Configured in [backend/app/db/session.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/app/db/session.py) with `pool_pre_ping=True`, `pool_size`, `max_overflow`, `pool_timeout`, and `pool_recycle`.
- **Credential handling:** Loaded solely from environment variables (`DATABASE_URL` or `POSTGRES_*`). No database passwords are hardcoded in Python source files.
- **Migrations:** Managed by Alembic under `backend/alembic/`, with initial schema migration [20261208_0001_initial_schema.py](file:///c:/Users/naidu/OneDrive/Desktop/Capstone/backend/alembic/versions/20261208_0001_initial_schema.py).
