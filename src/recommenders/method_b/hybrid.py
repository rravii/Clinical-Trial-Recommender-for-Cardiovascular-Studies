from __future__ import annotations

from sentence_transformers import SentenceTransformer, CrossEncoder
from typing import Optional

from src.recommenders.shared import age_matches, bm25_scores, overlap_score, score_band, sex_matches


IMPORTANT_KEYWORDS = (
    "heart",
    "cardiac",
    "cardio",
    "hypertension",
    "failure",
    "arrhythmia",
    "atrial",
    "ventricular",
    "coronary",
    "myocardial",
    "stroke",
    "ischemia",
    "angina",
    "pulmonary",
    "arterial",
)


def _hybrid_score(
    query_text: str,
    document_text: str,
    semantic_score: float,
    lexical_score: float,
    metadata: dict,
) -> tuple[float, dict[str, float]]:
    """
    Compute hybrid score combining semantic similarity, BM25 lexical match, and eligibility signals.
    
    Weights:
    - 60% semantic similarity (from embeddings)
    - 20% BM25 lexical match over the candidate pool
    - 12% metadata keyword hits (title + intervention + phase)
    - 8% age eligibility bonus
    - 8% sex eligibility bonus (if matched)
    """
    metadata_text = (
        metadata.get("Title", "")
        + " " + metadata.get("Intervention", "")
        + " " + metadata.get("Phase", "")
    )
    keyword_hits = overlap_score(query_text, metadata_text)

    age_bonus = 0.04 if age_matches(metadata, metadata.get("_patient_age", 50.0)) else 0.0
    sex_bonus = 0.04 if sex_matches(metadata.get("Sex"), metadata.get("_patient_sex", "ALL")) else 0.0

    total = (
        0.60 * semantic_score
        + 0.20 * lexical_score
        + 0.12 * keyword_hits
        + age_bonus
        + sex_bonus
    )

    details = {
        "semantic_score": round(semantic_score, 3),
        "bm25_score": round(lexical_score, 3),
        "keyword_hits": round(keyword_hits, 3),
        "age_bonus": round(age_bonus, 3),
        "sex_bonus": round(sex_bonus, 3),
    }
    return total, details


def retrieve(
    *,
    collection,
    model: SentenceTransformer,
    patient_query: str,
    patient_age: float,
    patient_sex: str,
    top_k: int,
    candidate_multiplier: int = 15,
    cross_encoder: Optional[CrossEncoder] = None,
    rerank_top_k: int = 10,
):
    """
    Method B: Hybrid eligibility-aware reranking.
    
    Retrieves more candidates semantically, then re-ranks using:
    - Semantic similarity (primary)
    - Text overlap with query
    - Keyword hits in metadata
    - Eligibility bonuses (age, sex match)
    """
    query_text = str(patient_query or "").strip() or "clinical trial"
    query_vector = model.encode([query_text]).tolist()
    results = collection.query(
        query_embeddings=query_vector,
        n_results=max(80, top_k * candidate_multiplier),
        include=["metadatas", "distances", "documents"],
    )

    candidates = []
    ids = results.get("ids", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    documents = results.get("documents", [[]])[0]

    for nct_id, meta, distance, document in zip(ids, metadatas, distances, documents):
        if not age_matches(meta, patient_age):
            continue
        if not sex_matches(meta.get("Sex"), patient_sex):
            continue

        meta = dict(meta)
        meta["_patient_age"] = patient_age
        meta["_patient_sex"] = patient_sex

        semantic_score = 1.0 / (1.0 + float(distance))
        candidates.append(
            {
                "nct_id": nct_id,
                "metadata": meta,
                "distance": float(distance),
                "document": document or "",
                "semantic_score": semantic_score,
            }
        )

    bm25_raw_scores = bm25_scores(query_text, [candidate["document"] or candidate["metadata"].get("Title", "") for candidate in candidates])
    max_bm25_score = max(bm25_raw_scores) if bm25_raw_scores else 0.0

    for candidate, bm25_raw_score in zip(candidates, bm25_raw_scores):
        lexical_score = bm25_raw_score / max_bm25_score if max_bm25_score > 0 else 0.0
        hybrid_score, details = _hybrid_score(
            patient_query,
            candidate["document"],
            candidate["semantic_score"],
            lexical_score,
            candidate["metadata"],
        )

        candidate["bm25_score"] = lexical_score
        candidate["hybrid_score"] = hybrid_score
        candidate["final_score"] = hybrid_score
        candidate["score_band"] = score_band(hybrid_score)
        candidate["score_details"] = details
        candidate["method"] = "Method B - Hybrid Reranking"

    if cross_encoder is not None and candidates:
        rerank_candidates = candidates[:rerank_top_k]
        pair_texts = [[query_text, cand["document"] or cand["metadata"].get("Title", "")] for cand in rerank_candidates]
        rerank_scores = cross_encoder.predict(pair_texts)
        for cand, score in zip(rerank_candidates, rerank_scores):
            cand["rerank_score"] = float(score)
            cand["final_score"] = float(score)

        rerank_candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
        candidates = rerank_candidates + candidates[rerank_top_k:]
    else:
        candidates.sort(key=lambda item: item["hybrid_score"], reverse=True)

    return candidates[:top_k]
