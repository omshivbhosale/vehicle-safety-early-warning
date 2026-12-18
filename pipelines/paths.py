"""Where the app finds its data and models.

Locally everything lives in data/ (built by the pipelines and training scripts).
The hosted demo has no data/ folder, so it reads the small committed demo_data/
folder instead (built with python -m pipelines.demo). VSEW_DATA_DIR overrides both.

The complaint classifier is read from data/distilbert_multilabel/best, or from
VSEW_CLASSIFIER: a local folder or a Hugging Face model id.
"""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FULL_DATA = ROOT / "data"
DEMO_DATA = ROOT / "demo_data"


def data_dir() -> Path:
    if os.environ.get("VSEW_DATA_DIR"):
        return Path(os.environ["VSEW_DATA_DIR"])
    if (FULL_DATA / "results" / "current_alerts.json").exists():
        return FULL_DATA
    return DEMO_DATA


DATA_DIR = data_dir()
RESULTS = DATA_DIR / "results"
COMPLAINTS = DATA_DIR / "processed" / "complaints_clean.parquet"
RECENT_NAME = "complaints_recent.parquet"  # written by pipelines.refresh
PANEL = DATA_DIR / "processed" / "recall_panel.parquet"
ALERTS = RESULTS / "current_alerts.json"
CLASSIFIER = os.environ.get("VSEW_CLASSIFIER") or str(
    FULL_DATA / "distilbert_multilabel" / "best"
)
IS_DEMO = DATA_DIR == DEMO_DATA


def classifier_available() -> bool:
    """True if the classifier is a local folder that exists or a Hugging Face model id."""
    if os.environ.get("VSEW_CLASSIFIER"):
        return True
    return Path(CLASSIFIER).exists()
