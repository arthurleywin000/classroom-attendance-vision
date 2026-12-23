# InsightFace `buffalo_l` Pilot Dataset Directory

Place consented pilot volunteer images here (gitignored — never committed to Git).

Expected structure (3–5 consenting volunteers, 3–5 clear images per volunteer with varied angles and expressions):

```text
vision/datasets/pilot_insightface/
├── volunteer_01/
│   ├── img_01.jpg
│   ├── img_02.jpg
│   └── img_03.jpg
├── volunteer_02/
│   └── ...
└── volunteer_03/
    └── ...
```

Run the pilot validation script (with optional rollback-isolated PostgreSQL `pgvector` test):

```powershell
backend\.venv\Scripts\python.exe vision\scripts\run_buffalo_l_pilot.py --pilot-dir vision\datasets\pilot_insightface --test-db-rollback
```

> **Privacy note:** Keep this pilot dataset strictly separate from final evaluation data and do not use random web images or unconsented student photos.
