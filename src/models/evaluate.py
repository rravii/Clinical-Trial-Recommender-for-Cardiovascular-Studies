from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

import os
import sys

# Get the absolute path of the 'heartmatch_recommender' directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Add it to Python's path
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.paths import PROCESSED_DIR, REPORTS_DIR, ensure_data_directories


optuna.logging.set_verbosity(optuna.logging.WARNING)


def introduce_errors(text: str) -> str:
    text = text.replace("clinical trial", "clnicaltril")
    text = text.replace("patient", "ptnt")
    return re.sub(r"\s+", "", text[:20]) + text[20:]


def build_patient_query(row: pd.Series) -> str:
    age_text = str(row.get("MinAge", "adult")).strip() or "adult"
    sex_text = str(row.get("Sex", "ALL")).strip().lower()
    condition = str(row.get("Condition", "clinical problem")).strip()
    intervention = str(row.get("Intervention", "treatment")).strip()
    summary = str(row.get("Summary", "")).strip()

    return (
        f"Patient query for a {age_text} {sex_text} patient with {condition}. "
        f"Looking for a trial involving {intervention}. {summary}"
    )


def compute_ranking_metrics(ranked_ids: list[str], relevant_id: str, k: int) -> dict[str, float]:
    top_k = ranked_ids[:k]
    hit = 1.0 if relevant_id in top_k else 0.0
    rank = top_k.index(relevant_id) + 1 if relevant_id in top_k else None
    return {
        "precision_at_k": hit / k,
        "recall_at_k": hit,
        "ndcg_at_k": 1.0 / math.log2(rank + 1) if rank is not None else 0.0,
        "mrr": 1.0 / rank if rank is not None else 0.0,
    }


def evaluate_ranker(relevant_ids: list[str], corpus_ids: list[str], score_matrix: np.ndarray, k: int = 10) -> dict[str, float]:
    metrics = []
    for scores, relevant_id in zip(score_matrix, relevant_ids):
        ranking = [corpus_ids[i] for i in np.argsort(scores)[::-1]]
        metrics.append(compute_ranking_metrics(ranking, relevant_id, k=k))

    summary = pd.DataFrame(metrics).mean().to_dict()
    summary["queries"] = len(relevant_ids)
    summary["top_k"] = k
    return summary


def build_tfidf_model(ngram_range: tuple[int, int], max_features: int, min_df: int) -> TfidfVectorizer:
    return TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        min_df=min_df,
        stop_words="english",
    )


def run_evaluation(input_path: str | Path | None = None) -> dict[str, dict[str, float]]:
    ensure_data_directories()
    input_path = Path(input_path) if input_path is not None else PROCESSED_DIR / "cardio_trials_cleaned_final.csv"
    df = pd.read_csv(input_path).fillna("")

    corpus_ids = df["NCTId"].tolist()
    corpus_texts = df["Full_Text"].tolist()

    sample_df = df.sample(n=min(40, len(df)), random_state=42).reset_index(drop=True)
    query_texts = [build_patient_query(row) for _, row in sample_df.iterrows()]
    relevant_ids = sample_df["NCTId"].tolist()

    model = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")
    corpus_embeddings = model.encode(corpus_texts, normalize_embeddings=True, show_progress_bar=False)
    query_embeddings = model.encode(query_texts, normalize_embeddings=True, show_progress_bar=False)
    sbert_scores = cosine_similarity(query_embeddings, corpus_embeddings)

    def objective(trial: optuna.Trial) -> float:
        ngram_low = trial.suggest_int("ngram_low", 1, 2)
        ngram_high = trial.suggest_int("ngram_high", ngram_low, 3)
        max_features = trial.suggest_categorical("max_features", [2000, 5000, 10000])
        min_df = trial.suggest_int("min_df", 1, 3)

        vectorizer = build_tfidf_model((ngram_low, ngram_high), max_features, min_df)
        tfidf_corpus = vectorizer.fit_transform(corpus_texts)
        tfidf_queries = vectorizer.transform(query_texts)
        scores = (tfidf_queries @ tfidf_corpus.T).toarray()
        metrics = evaluate_ranker(relevant_ids, corpus_ids, scores, k=10)
        return metrics["recall_at_k"]

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=12)

    best_params = study.best_params
    tfidf_vectorizer = build_tfidf_model(
        (best_params["ngram_low"], best_params["ngram_high"]),
        best_params["max_features"],
        best_params["min_df"],
    )
    tfidf_corpus = tfidf_vectorizer.fit_transform(corpus_texts)
    tfidf_queries = tfidf_vectorizer.transform(query_texts)
    tfidf_scores = (tfidf_queries @ tfidf_corpus.T).toarray()

    sbert_metrics = evaluate_ranker(relevant_ids, corpus_ids, sbert_scores, k=10)
    tfidf_metrics = evaluate_ranker(relevant_ids, corpus_ids, tfidf_scores, k=10)

    perturbed_query_texts = [introduce_errors(text) for text in query_texts]
    perturbed_query_embeddings = model.encode(perturbed_query_texts, normalize_embeddings=True, show_progress_bar=False)
    perturbed_sbert_scores = cosine_similarity(perturbed_query_embeddings, corpus_embeddings)
    perturbed_sbert_metrics = evaluate_ranker(relevant_ids, corpus_ids, perturbed_sbert_scores, k=10)

    perturbed_tfidf_queries = tfidf_vectorizer.transform(perturbed_query_texts)
    perturbed_tfidf_scores = (perturbed_tfidf_queries @ tfidf_corpus.T).toarray()
    perturbed_tfidf_metrics = evaluate_ranker(relevant_ids, corpus_ids, perturbed_tfidf_scores, k=10)

    report = {
        "sbert": sbert_metrics,
        "tfidf": tfidf_metrics,
        "sbert_perturbed": perturbed_sbert_metrics,
        "tfidf_perturbed": perturbed_tfidf_metrics,
        "tfidf_best_params": best_params,
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "retrieval_evaluation.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_path = REPORTS_DIR / "retrieval_evaluation.md"
    md_path.write_text(
        "# Retrieval Evaluation\n\n"
        f"- Queries: {len(query_texts)}\n"
        f"- SBERT Recall@10: {sbert_metrics['recall_at_k']:.3f}\n"
        f"- SBERT NDCG@10: {sbert_metrics['ndcg_at_k']:.3f}\n"
        f"- TF-IDF Recall@10: {tfidf_metrics['recall_at_k']:.3f}\n"
        f"- TF-IDF NDCG@10: {tfidf_metrics['ndcg_at_k']:.3f}\n"
        f"- SBERT Perturbed Recall@10: {perturbed_sbert_metrics['recall_at_k']:.3f}\n"
        f"- TF-IDF Perturbed Recall@10: {perturbed_tfidf_metrics['recall_at_k']:.3f}\n"
        f"- Tuned TF-IDF params: {best_params}\n",
        encoding="utf-8",
    )

    print(md_path.read_text(encoding="utf-8"))
    return report


if __name__ == "__main__":
    run_evaluation()
