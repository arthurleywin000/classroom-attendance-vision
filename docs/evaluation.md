# Evaluation plan

Do not claim performance improvements until measured on a documented test set.

| Area | Measures |
|---|---|
| Recognition | Accuracy, precision, recall, F1, FAR, FRR, TAR, EER |
| Tracking | Track continuity / ID switches, face-to-person association success |
| Attendance | Session-level false present, false absent, presence ratio error |
| Runtime | FPS, end-to-end inference latency, vector query latency, attendance processing time |
| Conditions | Pose, occlusion, illumination, face size/resolution, camera distance |

## Experimental comparisons from Review 2
- ArcFace baseline vs AdaFace candidate.
- FIQA on/off or quality-weighted vs unweighted observations.
- Face-only recognition vs track-level temporal fusion.
- Presence decision policies: hysteresis vs Bayesian/HMM candidate.

Record dataset composition, train/validation/test separation, thresholds, hardware, model versions and confidence intervals. Calibrate open-set thresholds on validation data, not on the final test set.
