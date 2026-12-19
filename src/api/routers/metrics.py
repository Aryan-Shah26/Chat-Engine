import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from src.store import db
from src.store.db import get_metrics_summary

router = APIRouter(prefix="/collections", tags=["metrics"])
benchmark_router = APIRouter(prefix="/benchmark", tags=["benchmark"])
BENCHMARK_RESULTS = Path(__file__).resolve().parents[3] / "benchmark" / "results"


@router.get("/{collection_id}/metrics/summary")
def metrics_summary(collection_id: str):
    if not db.get_collection(collection_id):
        raise HTTPException(404, "Collection not found")
    return get_metrics_summary(collection_id)


@benchmark_router.get("/latest")
def benchmark_latest():
    """Serve the last `python -m benchmark.run` output for dashboard display."""
    latest_path = BENCHMARK_RESULTS / "latest.json"
    if not latest_path.exists():
        return {"available": False}
    payload = json.loads(latest_path.read_text())
    baseline_path = BENCHMARK_RESULTS / "baseline.json"
    if baseline_path.exists():
        payload["baseline"] = json.loads(baseline_path.read_text())
    payload["available"] = True
    return payload