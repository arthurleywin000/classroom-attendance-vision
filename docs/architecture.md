# Architecture and flow

```mermaid
flowchart TD
    A[Phone camera prototype / future multi-camera] --> B[Frame capture]
    B --> C[Person + face detection]
    C --> D[Person tracking]
    C --> E[Face-to-person association]
    D --> E
    E --> F[FIQA quality gate]
    F --> G[Face alignment + ArcFace embedding]
    G --> H[pgvector / HNSW top-K search]
    H --> I{Threshold + margin + open-set check}
    I -->|Reliable| J[Track-level quality-weighted fusion]
    I -->|Unknown / ambiguous| K[Teacher review queue]
    J --> L[Session presence estimation]
    L --> M[Attendance records]
    K --> M
    M --> N[FastAPI REST API]
    N --> O[React teacher dashboard]
    M <--> P[(PostgreSQL + pgvector)]
```

## Service boundaries
- Vision worker: capture, detection, tracking, quality, embeddings, association and fusion.
- Identity/presence layer: candidate matching, rejection, session presence and review routing.
- FastAPI: student/class/session APIs, enrollment workflow, attendance, audit and reports.
- PostgreSQL + pgvector: operational records and embedding similarity search.
- React: teacher review, live session status, attendance finalization and reports.

## Deployment target
Prototype: one smartphone camera streams to a laptop running the vision worker/API; PostgreSQL can run locally via Docker. Later, camera adapters can support multiple fixed cameras and zones.
