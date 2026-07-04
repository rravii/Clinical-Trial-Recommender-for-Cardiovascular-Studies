import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.models.evaluation_utils import load_ground_truth_queries
from src.recommenders.method_b.hybrid import _hybrid_score
from src.recommenders.shared import bm25_scores, build_search_query


class _FakeCollection:
    def __init__(self, ids):
        self._ids = ids

    def get(self, limit=10000, include=None):
        return {"ids": list(self._ids)}


def test_hybrid_score_prefers_stronger_semantic_match():
    high_semantic_score = 0.80
    lower_semantic_score = 0.70

    high_semantic_total, _ = _hybrid_score(
        "heart failure study",
        "heart failure treatment trial",
        high_semantic_score,
        0.0,
        {"Title": "Heart Failure Trial", "Intervention": "Drug", "Phase": "Phase II"},
    )
    lower_semantic_total, _ = _hybrid_score(
        "heart failure study",
        "cardiac rehab program",
        lower_semantic_score,
        0.0,
        {"Title": "Cardiac Rehab", "Intervention": "Exercise", "Phase": "Phase I"},
    )

    assert high_semantic_total > lower_semantic_total


def test_bm25_scores_rank_exact_term_matches_higher():
    scores = bm25_scores(
        "heart failure trial",
        [
            "heart failure treatment trial",
            "exercise rehab program",
        ],
    )

    assert scores[0] > scores[1]
    assert scores[0] > 0.0


def test_load_ground_truth_queries_supports_expected_trial_schema():
    collection = _FakeCollection(["NCT07120789"])

    queries = load_ground_truth_queries(
        collection=collection,
        model=None,
        ground_truth_path="data/ground_truth.json",
        top_k=5,
    )

    assert queries
    first = queries[0]
    assert isinstance(first["patient_age"], float)
    assert first["patient_sex"] == "Male"
    assert first["relevant_trial_ids"]
    assert all(isinstance(item, str) for item in first["relevant_trial_ids"])


def test_build_search_query_expands_condition_terms():
    query = build_search_query(
        "The patient has fatigue and shortness of breath.",
        patient_age=55,
        patient_sex="Male",
        condition="Heart Failure",
    )

    assert "heart failure" in query.lower()
    assert "cardiac" in query.lower()
    assert "fatigue" in query.lower()
    assert "shortness of breath" in query.lower()
