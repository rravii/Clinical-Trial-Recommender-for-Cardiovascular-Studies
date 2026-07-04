from __future__ import annotations

from sentence_transformers import SentenceTransformer

from src.recommenders.shared import age_matches, sex_matches


def retrieve(
    *,
    collection,
    model: SentenceTransformer,
    patient_query: str,
    patient_age: float,
    patient_sex: str,
    top_k: int,
    candidate_multiplier: int = 10,
):
    """
    Method A: Baseline semantic retrieval with age/sex filtering.
    
    Only uses semantic similarity + demographic filters.
    """
    query_text = str(patient_query or "").strip() or "clinical trial"
    query_vector = model.encode([query_text]).tolist()
    results = collection.query(
        query_embeddings=query_vector,
        n_results=max(100, top_k * candidate_multiplier),  # Increased from 25
        include=["metadatas", "distances", "documents"],
    )

    ranked = []
    ids = results.get("ids", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]
    documents = results.get("documents", [[]])[0]

    for nct_id, meta, distance, document in zip(ids, metadatas, distances, documents):
        if not age_matches(meta, patient_age):
            continue
        if not sex_matches(meta.get("Sex"), patient_sex):
            continue

        semantic_score = 1.0 / (1.0 + float(distance))
        ranked.append(
            {
                "nct_id": nct_id,
                "metadata": meta,
                "distance": float(distance),
                "document": document or "",
                "semantic_score": semantic_score,
                "hybrid_score": semantic_score,
                "final_score": semantic_score,
                "method": "Method A - Baseline Semantic",
            }
        )

        if len(ranked) >= top_k:
            break

    return ranked
