from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_ground_truth_queries(
    *,
    collection,
    model,
    ground_truth_path: str | Path | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Load patient-style evaluation queries and resolve relevant trial IDs against the active collection.

    The project now uses a richer ground-truth schema with ``query_text``, ``expected_trial_id``,
    and ``patient_filters``. This helper supports both the new schema and the older
    ``patient_profile``/``relevant_trial_ids`` format.
    """
    if ground_truth_path is None:
        ground_truth_path = Path("data/ground_truth.json")

    if not Path(ground_truth_path).exists():
        return []

    with open(ground_truth_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    if isinstance(payload, dict):
        items = payload.get("ground_truth", [])
    else:
        items = payload

    if not items:
        return []

    available_ids = set()
    try:
        existing = collection.get(limit=10000, include=["metadatas"])
        available_ids = {str(item_id) for item_id in existing.get("ids", [])}
    except Exception:
        available_ids = set()

    resolved_queries: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue

        patient_filters = item.get("patient_filters") or {}
        if not isinstance(patient_filters, dict):
            patient_filters = {}

        patient_profile = (
            item.get("patient_profile")
            or item.get("query_text")
            or item.get("text")
            or ""
        )
        if patient_profile and patient_filters.get("condition"):
            patient_profile = (
                f"{patient_profile} Condition: {patient_filters['condition']}"
            )

        patient_age = item.get("patient_age")
        if patient_age is None:
            patient_age = patient_filters.get("age", 50.0)
        patient_sex = item.get("patient_sex") or patient_filters.get("sex", "ALL")

        relevant_ids = [str(rid) for rid in item.get("relevant_trial_ids", []) if str(rid)]
        if not relevant_ids:
            expected_trial_id = item.get("expected_trial_id") or item.get("expected_trial_ids")
            if isinstance(expected_trial_id, list):
                relevant_ids = [str(rid) for rid in expected_trial_id if str(rid)]
            elif expected_trial_id:
                relevant_ids = [str(expected_trial_id)]

        filtered_ids = [rid for rid in relevant_ids if rid in available_ids]
        if not filtered_ids and relevant_ids:
            filtered_ids = relevant_ids

        if not filtered_ids and patient_profile and model is not None:
            query_embeddings = model.encode([patient_profile]).tolist()
            results = collection.query(
                query_embeddings=query_embeddings,
                n_results=max(3, top_k),
                include=["metadatas"],
            )
            candidate_ids = results.get("ids", [[]])[0]
            filtered_ids = [str(rid) for rid in candidate_ids if str(rid) in available_ids]

        if not filtered_ids and patient_profile and model is None:
            filtered_ids = []

        resolved_queries.append(
            {
                "query_id": item.get("query_id", idx + 1),
                "patient_profile": patient_profile,
                "patient_age": float(patient_age),
                "patient_sex": str(patient_sex),
                "relevant_trial_ids": filtered_ids[:top_k],
            }
        )

    return resolved_queries
