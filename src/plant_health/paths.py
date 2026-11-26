"""Repository paths. Persisted paths are relative to ROOT."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = Path("configs")
DATA = Path("data")
RAW = DATA / "raw"
MANIFESTS = DATA / "manifests"
METADATA = DATA / "metadata"
WEIGHTS_DIR = Path("weights")
RUNS = Path("runs")
PLANS = Path("plans")
DECISIONS = Path("decisions")
RESULTS = Path("results")
LOGS = Path("logs")
DOWNLOADS = Path("downloads")
SOURCE = Path("src")


def relative(path):
    return Path(os.path.relpath(ROOT / path, ROOT))
