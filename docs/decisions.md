# Initial implementation decisions

- **Prototype camera:** smartphone stream to laptop, matching Review 2.
- **Face model:** ArcFace baseline; AdaFace is a comparison candidate, not assumed superior.
- **Face quality:** FIQA interface first; evaluate SER-FIQ / CR-FIQA before fixing a dependency.
- **Tracking:** isolate behind an adapter so ByteTrack and DeepSORT can be compared.
- **Identity:** open-set matching; unknown and ambiguous observations remain unresolved / reviewable.
- **Attendance:** session-level presence from repeated evidence, never one-frame identity.
- **Storage:** PostgreSQL + pgvector; HNSW cosine index scaffolded for 512-D embeddings. Confirm actual embedding dimensions from the chosen model.
- **Frontend/backend:** React + FastAPI REST API.
- **Deployment:** ONNX Runtime optional; defer optimization until baseline profiling.

These are project starting decisions based on the reviews, not final experimental findings.
