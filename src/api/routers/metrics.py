from fastapi import APIRouter, HTTPException

from src.store import db
from src.store.db import get_metrics_summary

router = APIRouter(prefix="/collections", tags=["metrics"])


@router.get("/{collection_id}/metrics/summary")
def metrics_summary(collection_id: str):
    if not db.get_collection(collection_id):
        raise HTTPException(404, "Collection not found")
    return get_metrics_summary(collection_id)
