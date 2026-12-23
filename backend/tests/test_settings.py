from app.settings import Settings


def test_parse_cors_origins_csv():
    cfg = Settings(cors_origins="http://localhost:5173, http://127.0.0.1:5173")
    assert cfg.cors_origins == ["http://localhost:5173", "http://127.0.0.1:5173"]


def test_parse_cors_origins_json():
    cfg = Settings(cors_origins='["http://localhost:5173"]')
    assert cfg.cors_origins == ["http://localhost:5173"]
