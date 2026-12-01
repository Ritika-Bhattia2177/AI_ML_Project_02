from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.config import BACKEND_DIR, Settings
from backend.app.main import create_app


@pytest.fixture
def customer_record() -> dict:
    dataset = BACKEND_DIR / "ml/data/processed/cleaned_customer_churn.csv"
    frame = pd.read_csv(dataset).head(1).drop(columns=["Churn"])
    return json.loads(frame.to_json(orient="records"))[0]


@pytest.fixture
def model_dir() -> Path:
    return BACKEND_DIR / "ml/models/telco_churn_20261125T162655Z"


@pytest.fixture
def client(tmp_path: Path, model_dir: Path):
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'test_finguard.sqlite3').as_posix()}",
        model_run_dir=model_dir,
        risk_config_path=None,
        cors_origins=("http://localhost:5173",),
        max_upload_bytes=1024 * 1024,
        max_batch_records=50,
    )
    application = create_app(settings=settings)
    with TestClient(application) as test_client:
        yield test_client
