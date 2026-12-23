# Vision pipeline integration

The reviews describe this sequence:

1. Read camera stream (phone prototype; multiple fixed RGB cameras later).
2. Detect person/body boxes and face boxes.
3. Track people with ByteTrack or DeepSORT.
4. Associate each face detection with a person track.
5. Run FIQA (candidate: SER-FIQ / CR-FIQA) to screen or weight face observations.
6. Align face and extract embedding (ArcFace baseline; AdaFace comparison).
7. Search enrolled templates with pgvector/HNSW and apply threshold + margin.
8. Fuse reliable identity evidence over the track history.
9. Estimate presence across session time windows (hysteresis or Bayesian/HMM candidate).
10. Persist attendance; route unknown/ambiguous cases to teacher review.

## Critical distinction
A `tracker_local_id` only links detections over time. It must never be treated as a confirmed student identity. Identity comes from validated face evidence and temporal consistency.

## Suggested module boundaries
- `capture.py`: camera/RTSP/phone stream adapters
- `detection.py`: person and face detectors
- `tracking.py`: ByteTrack/DeepSORT adapter
- `association.py`: face-to-person spatial/temporal association
- `quality.py`: FIQA interface
- `embedding.py`: ArcFace/AdaFace model adapter
- `matching.py`: pgvector top-K search, open-set threshold and margin
- `fusion.py`: quality-weighted track-level evidence fusion
- `presence.py`: session presence model
- `pipeline.py`: orchestration

Model weights, licenses, deployment constraints and actual thresholds must be checked before selecting production dependencies.
