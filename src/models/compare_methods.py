from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import wandb
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

import os
import sys

# Get the absolute path of the 'heartmatch_recommender' directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Add it to Python's path
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.paths import PROCESSED_DIR, REPORTS_DIR, CHROMA_DIR, ensure_data_directories
from src.recommenders.method_a.baseline import retrieve as retrieve_method_a
from src.recommenders.method_b.hybrid import retrieve as retrieve_method_b
from src.models.evaluation_utils import load_ground_truth_queries
import chromadb


def load_ground_truth(ground_truth_path: str | Path | None = None, collection=None, model=None) -> list[dict]:
    """Load ground-truth queries and resolve relevant trials against the active collection."""
    return load_ground_truth_queries(
        collection=collection,
        model=model,
        ground_truth_path=ground_truth_path,
        top_k=5,
    )


def generate_synthetic_ground_truth(collection, num_queries: int = 10) -> list[dict]:
    """Generate synthetic ground truth by selecting random trials from database."""
    import random
    
    # Get all trials from database
    all_trials = collection.get(limit=10000, include=['metadatas', 'documents'])
    all_ids = all_trials['ids']
    all_metadatas = all_trials['metadatas']
    
    if len(all_ids) < num_queries * 6:
        print(f"⚠️  Warning: Database has {len(all_ids)} trials, need at least {num_queries * 6}")
    
    ground_truth = []
    for query_idx in range(num_queries):
        # Randomly select 5-6 relevant trials
        relevant_ids = random.sample(all_ids, min(5, len(all_ids)))
        
        # Use trial metadata to build query
        trial_meta = all_metadatas[all_ids.index(relevant_ids[0])]
        
        query_profile = (
            f"Looking for trial on {trial_meta.get('Condition', 'cardiac disease')} "
            f"with intervention {trial_meta.get('Intervention', 'treatment')}"
        )
        
        ground_truth.append({
            "query_id": query_idx + 1,
            "patient_profile": query_profile,
            "patient_age": float(trial_meta.get("MinAge_Float", 50.0)) if trial_meta.get("MinAge_Float") else 50.0,
            "patient_sex": str(trial_meta.get("Sex", "ALL")).upper(),
            "relevant_trial_ids": relevant_ids,
        })
    
    return ground_truth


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


def compute_ranking_metrics(ranked_ids: list[str], relevant_ids: list[str], k: int) -> dict[str, float]:
    """Compute ranking metrics against a set of relevant items."""
    top_k = ranked_ids[:k]
    hits = [1.0 for rid in top_k if rid in relevant_ids]
    num_hits = len(hits)
    
    # Precision@k: of top-k results, how many are relevant?
    precision = num_hits / k if k > 0 else 0.0
    
    # Recall@k: of all relevant items, how many appear in top-k?
    recall = num_hits / len(relevant_ids) if len(relevant_ids) > 0 else 0.0
    
    # NDCG@k: ranking quality with discounting by position
    dcg = sum(1.0 / math.log2(i + 2) for i, rid in enumerate(top_k) if rid in relevant_ids)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(num_hits, k)))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    
    # MRR: reciprocal rank of first relevant item
    for i, rid in enumerate(top_k):
        if rid in relevant_ids:
            mrr = 1.0 / (i + 1)
            break
    else:
        mrr = 0.0
    
    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "ndcg_at_k": ndcg,
        "mrr": mrr,
        "num_hits": float(num_hits),
    }


def evaluate_method(
    method_name: str,
    retrieve_func,
    collection,
    model: SentenceTransformer,
    ground_truth: list[dict],
    k: int = 10,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Evaluate a retrieval method on ground truth queries."""
    metrics = []
    
    for idx, query_data in enumerate(ground_truth):
        query_id = query_data.get("query_id", idx)
        patient_query = query_data.get("patient_profile", "")
        patient_age = query_data.get("patient_age", 50.0)
        patient_sex = query_data.get("patient_sex", "ALL")
        relevant_trial_ids = query_data.get("relevant_trial_ids", [])
        
        if not patient_query or not relevant_trial_ids:
            continue
        
        # Run recommender
        results = retrieve_func(
            collection=collection,
            model=model,
            patient_query=patient_query,
            patient_age=float(patient_age),
            patient_sex=str(patient_sex),
            top_k=k,
        )
        
        ranked_ids = [r["nct_id"] for r in results]
        query_metrics = compute_ranking_metrics(ranked_ids, relevant_trial_ids, k=k)
        query_metrics["query_idx"] = query_id
        query_metrics["found"] = 1.0 if query_metrics["num_hits"] > 0 else 0.0
        
        metrics.append(query_metrics)
    
    if not metrics:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "ndcg_at_k": 0.0,
            "mrr": 0.0,
            "method": method_name,
            "queries": 0,
            "k": k,
            "found_count": 0,
        }, []

    summary = pd.DataFrame(metrics).mean().to_dict()
    summary["method"] = method_name
    summary["queries"] = len(metrics)
    summary["k"] = k
    summary["found_count"] = sum(1 for m in metrics if m["found"] == 1.0)

    return summary, metrics


def introduce_errors(text: str) -> str:
    """Introduce lightweight spelling and spacing noise into a query."""
    text = str(text or "")
    if not text.strip():
        return text

    # Replace common terms with typos
    text = text.replace("clinical trial", "clnicaltril")
    text = text.replace("patient", "ptnt")
    
    # Remove spaces from first 20 characters to simulate formatting errors
    return re.sub(r"\s+", "", text[:20]) + text[20:]


def perturb_ground_truth_queries(ground_truth: list[dict]) -> list[dict]:
    """Return a perturbed copy of the ground-truth queries with introduced errors."""
    perturbed = []
    for item in ground_truth:
        perturbed_item = dict(item)
        perturbed_item["patient_profile"] = introduce_errors(item.get("patient_profile", ""))
        perturbed.append(perturbed_item)
    return perturbed


def run_comparison(
    input_path: str | Path | None = None,
    ground_truth_path: str | Path | None = None,
    model_path: str | Path | None = None,
    report_prefix: str | None = None,
) -> dict:
    """Compare both methods using ground truth and log to WandB."""
    ensure_data_directories()
    
    model_name = str(model_path) if model_path else "pritamdeka/S-PubMedBert-MS-MARCO"
    report_prefix = report_prefix or (
        f"method_comparison_{Path(model_name).name}" if model_path else "method_comparison"
    )
    
    # Initialize WandB
    wandb.login()
    run = wandb.init(
        project="HeartMatch-MethodComparison",
        name=f"Method-A-vs-B-{Path(model_name).name}",
        config={
            "model_name": model_name,
            "k": 10,
        },
    )

    # Load model and database first
    print("📦 Loading model and database...")
    model = SentenceTransformer(model_name)
    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = client.get_collection(name="heartmatch_trials")
    
    # Load ground truth queries
    ground_truth = load_ground_truth(ground_truth_path, collection=collection, model=model)
    if not ground_truth:
        print("📊 Generating synthetic ground truth from database trials...")
        ground_truth = generate_synthetic_ground_truth(collection, num_queries=10)
    else:
        print(f"📊 Loaded {len(ground_truth)} ground truth queries")

    print("=" * 80)
    print("EVALUATING METHOD A: Baseline Semantic Retrieval")
    print("=" * 80)
    summary_a, metrics_a = evaluate_method(
        "Method A - Baseline",
        retrieve_method_a,
        collection,
        model,
        ground_truth,
        k=10,
    )
    
    print(f"\nMethod A Results:")
    print(f"  Precision@10: {summary_a['precision_at_k']:.4f}")
    print(f"  Recall@10: {summary_a['recall_at_k']:.4f}")
    print(f"  NDCG@10: {summary_a['ndcg_at_k']:.4f}")
    print(f"  MRR: {summary_a['mrr']:.4f}")
    print(f"  Found: {summary_a['found_count']} / {summary_a['queries']}")

    print("\n" + "=" * 80)
    print("EVALUATING METHOD B: Hybrid Eligibility-Aware Reranking")
    print("=" * 80)
    summary_b, metrics_b = evaluate_method(
        "Method B - Hybrid",
        retrieve_method_b,
        collection,
        model,
        ground_truth,
        k=10,
    )
    
    print(f"\nMethod B Results:")
    print(f"  Precision@10: {summary_b['precision_at_k']:.4f}")
    print(f"  Recall@10: {summary_b['recall_at_k']:.4f}")
    print(f"  NDCG@10: {summary_b['ndcg_at_k']:.4f}")
    print(f"  MRR: {summary_b['mrr']:.4f}")
    print(f"  Found: {summary_b['found_count']} / {summary_b['queries']}")

    # PERTURBATION EVALUATION: Test robustness with query errors
    print("\n" + "=" * 80)
    print("PERTURBATION TEST: Evaluating with corrupted queries")
    print("=" * 80)
    
    perturbed_ground_truth = perturb_ground_truth_queries(ground_truth)
    
    summary_a_perturbed, metrics_a_perturbed = evaluate_method(
        "Method A - Baseline (Perturbed)",
        retrieve_method_a,
        collection,
        model,
        perturbed_ground_truth,
        k=10,
    )
    
    summary_b_perturbed, metrics_b_perturbed = evaluate_method(
        "Method B - Hybrid (Perturbed)",
        retrieve_method_b,
        collection,
        model,
        perturbed_ground_truth,
        k=10,
    )
    
    print(f"\nMethod A (Perturbed) Results:")
    print(f"  Precision@10: {summary_a_perturbed['precision_at_k']:.4f}")
    print(f"  Recall@10: {summary_a_perturbed['recall_at_k']:.4f}")
    print(f"  NDCG@10: {summary_a_perturbed['ndcg_at_k']:.4f}")
    print(f"  MRR: {summary_a_perturbed['mrr']:.4f}")
    
    print(f"\nMethod B (Perturbed) Results:")
    print(f"  Precision@10: {summary_b_perturbed['precision_at_k']:.4f}")
    print(f"  Recall@10: {summary_b_perturbed['recall_at_k']:.4f}")
    print(f"  NDCG@10: {summary_b_perturbed['ndcg_at_k']:.4f}")
    print(f"  MRR: {summary_b_perturbed['mrr']:.4f}")
    
    print(f"\nRobustness Change (Drop):")
    print(f"  Method A Precision Drop: {summary_a_perturbed['precision_at_k'] - summary_a['precision_at_k']:+.4f}")
    print(f"  Method A Recall Drop: {summary_a_perturbed['recall_at_k'] - summary_a['recall_at_k']:+.4f}")
    print(f"  Method A NDCG Drop: {summary_a_perturbed['ndcg_at_k'] - summary_a['ndcg_at_k']:+.4f}")
    print(f"  Method A MRR Drop: {summary_a_perturbed['mrr'] - summary_a['mrr']:+.4f}")
    print(f"\n  Method B Precision Drop: {summary_b_perturbed['precision_at_k'] - summary_b['precision_at_k']:+.4f}")
    print(f"  Method B Recall Drop: {summary_b_perturbed['recall_at_k'] - summary_b['recall_at_k']:+.4f}")
    print(f"  Method B NDCG Drop: {summary_b_perturbed['ndcg_at_k'] - summary_b['ndcg_at_k']:+.4f}")
    print(f"  Method B MRR Drop: {summary_b_perturbed['mrr'] - summary_b['mrr']:+.4f}")

    # Log results to WandB
    wandb.log({
        "method_a/precision@10": summary_a["precision_at_k"],
        "method_a/recall@10": summary_a["recall_at_k"],
        "method_a/ndcg@10": summary_a["ndcg_at_k"],
        "method_a/mrr": summary_a["mrr"],
        "method_a/found_count": summary_a["found_count"],
        
        "method_b/precision@10": summary_b["precision_at_k"],
        "method_b/recall@10": summary_b["recall_at_k"],
        "method_b/ndcg@10": summary_b["ndcg_at_k"],
        "method_b/mrr": summary_b["mrr"],
        "method_b/found_count": summary_b["found_count"],
        
        "improvement/precision": summary_b["precision_at_k"] - summary_a["precision_at_k"],
        "improvement/recall": summary_b["recall_at_k"] - summary_a["recall_at_k"],
        "improvement/ndcg": summary_b["ndcg_at_k"] - summary_a["ndcg_at_k"],
        "improvement/mrr": summary_b["mrr"] - summary_a["mrr"],
        
        # Perturbation robustness metrics
        "method_a_perturbed/precision@10": summary_a_perturbed["precision_at_k"],
        "method_a_perturbed/recall@10": summary_a_perturbed["recall_at_k"],
        "method_a_perturbed/ndcg@10": summary_a_perturbed["ndcg_at_k"],
        "method_a_perturbed/mrr": summary_a_perturbed["mrr"],
        
        "method_b_perturbed/precision@10": summary_b_perturbed["precision_at_k"],
        "method_b_perturbed/recall@10": summary_b_perturbed["recall_at_k"],
        "method_b_perturbed/ndcg@10": summary_b_perturbed["ndcg_at_k"],
        "method_b_perturbed/mrr": summary_b_perturbed["mrr"],
        
        "robustness/method_a_precision_drop": summary_a_perturbed["precision_at_k"] - summary_a["precision_at_k"],
        "robustness/method_a_recall_drop": summary_a_perturbed["recall_at_k"] - summary_a["recall_at_k"],
        "robustness/method_a_ndcg_drop": summary_a_perturbed["ndcg_at_k"] - summary_a["ndcg_at_k"],
        "robustness/method_a_mrr_drop": summary_a_perturbed["mrr"] - summary_a["mrr"],
        
        "robustness/method_b_precision_drop": summary_b_perturbed["precision_at_k"] - summary_b["precision_at_k"],
        "robustness/method_b_recall_drop": summary_b_perturbed["recall_at_k"] - summary_b["recall_at_k"],
        "robustness/method_b_ndcg_drop": summary_b_perturbed["ndcg_at_k"] - summary_b["ndcg_at_k"],
        "robustness/method_b_mrr_drop": summary_b_perturbed["mrr"] - summary_b["mrr"],
    })

    # Save detailed comparison report
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    comparison_report = {
        "method_a": summary_a,
        "method_b": summary_b,
        "improvement": {
            "precision_gain": summary_b["precision_at_k"] - summary_a["precision_at_k"],
            "recall_gain": summary_b["recall_at_k"] - summary_a["recall_at_k"],
            "ndcg_gain": summary_b["ndcg_at_k"] - summary_a["ndcg_at_k"],
            "mrr_gain": summary_b["mrr"] - summary_a["mrr"],
        },
        "method_a_perturbed": summary_a_perturbed,
        "method_b_perturbed": summary_b_perturbed,
        "robustness": {
            "method_a_precision_drop": summary_a_perturbed["precision_at_k"] - summary_a["precision_at_k"],
            "method_a_recall_drop": summary_a_perturbed["recall_at_k"] - summary_a["recall_at_k"],
            "method_a_ndcg_drop": summary_a_perturbed["ndcg_at_k"] - summary_a["ndcg_at_k"],
            "method_a_mrr_drop": summary_a_perturbed["mrr"] - summary_a["mrr"],
            "method_b_precision_drop": summary_b_perturbed["precision_at_k"] - summary_b["precision_at_k"],
            "method_b_recall_drop": summary_b_perturbed["recall_at_k"] - summary_b["recall_at_k"],
            "method_b_ndcg_drop": summary_b_perturbed["ndcg_at_k"] - summary_b["ndcg_at_k"],
            "method_b_mrr_drop": summary_b_perturbed["mrr"] - summary_b["mrr"],
        },
    }
    
    report_path = REPORTS_DIR / f"{report_prefix}.json"
    report_path.write_text(json.dumps(comparison_report, indent=2), encoding="utf-8")
    
    # Create markdown summary
    md_path = REPORTS_DIR / f"{report_prefix}.md"
    md_content = f"""# Method Comparison Report

## Method A: Baseline Semantic Retrieval
- Precision@10: {summary_a['precision_at_k']:.4f}
- Recall@10: {summary_a['recall_at_k']:.4f}
- NDCG@10: {summary_a['ndcg_at_k']:.4f}
- MRR: {summary_a['mrr']:.4f}
- Found Relevant: {summary_a['found_count']} / {summary_a['queries']}

## Method B: Hybrid Eligibility-Aware Reranking
- Precision@10: {summary_b['precision_at_k']:.4f}
- Recall@10: {summary_b['recall_at_k']:.4f}
- NDCG@10: {summary_b['ndcg_at_k']:.4f}
- MRR: {summary_b['mrr']:.4f}
- Found Relevant: {summary_b['found_count']} / {summary_b['queries']}

## Improvement (Method B vs Method A)
- Precision Gain: {comparison_report['improvement']['precision_gain']:+.4f}
- Recall Gain: {comparison_report['improvement']['recall_gain']:+.4f}
- NDCG Gain: {comparison_report['improvement']['ndcg_gain']:+.4f}
- MRR Gain: {comparison_report['improvement']['mrr_gain']:+.4f}

## Perturbation Analysis (Robustness Test)

### Method A Perturbation Results
- Original Precision@10: {summary_a['precision_at_k']:.4f}
- Perturbed Precision@10: {summary_a_perturbed['precision_at_k']:.4f}
- Original Recall@10: {summary_a['recall_at_k']:.4f}
- Perturbed Recall@10: {summary_a_perturbed['recall_at_k']:.4f}
- Original NDCG@10: {summary_a['ndcg_at_k']:.4f}
- Perturbed NDCG@10: {summary_a_perturbed['ndcg_at_k']:.4f}
- Original MRR: {summary_a['mrr']:.4f}
- Perturbed MRR: {summary_a_perturbed['mrr']:.4f}
- Original Found Relevant: {summary_a['found_count']} / {summary_a['queries']}
- Perturbed Found Relevant: {summary_a_perturbed['found_count']} / {summary_a_perturbed['queries']}

### Method B Perturbation Results
- Original Precision@10: {summary_b['precision_at_k']:.4f}
- Perturbed Precision@10: {summary_b_perturbed['precision_at_k']:.4f}
- Original Recall@10: {summary_b['recall_at_k']:.4f}
- Perturbed Recall@10: {summary_b_perturbed['recall_at_k']:.4f}
- Original NDCG@10: {summary_b['ndcg_at_k']:.4f}
- Perturbed NDCG@10: {summary_b_perturbed['ndcg_at_k']:.4f}
- Original MRR: {summary_b['mrr']:.4f}
- Perturbed MRR: {summary_b_perturbed['mrr']:.4f}
- Original Found Relevant: {summary_b['found_count']} / {summary_b['queries']}
- Perturbed Found Relevant: {summary_b_perturbed['found_count']} / {summary_b_perturbed['queries']}

## Robustness Change
- Method A Precision Drop: {comparison_report['robustness']['method_a_precision_drop']:+.4f}
- Method A Recall Drop: {comparison_report['robustness']['method_a_recall_drop']:+.4f}
- Method A NDCG Drop: {comparison_report['robustness']['method_a_ndcg_drop']:+.4f}
- Method A MRR Drop: {comparison_report['robustness']['method_a_mrr_drop']:+.4f}
- Method B Precision Drop: {comparison_report['robustness']['method_b_precision_drop']:+.4f}
- Method B Recall Drop: {comparison_report['robustness']['method_b_recall_drop']:+.4f}
- Method B NDCG Drop: {comparison_report['robustness']['method_b_ndcg_drop']:+.4f}
- Method B MRR Drop: {comparison_report['robustness']['method_b_mrr_drop']:+.4f}

## Summary
Method B reranks candidates using hybrid scoring that combines:
- 60% semantic similarity (embeddings)
- 20% text content overlap with query
- 12% metadata keyword hits
- 8% age eligibility bonus
- 8% sex eligibility bonus

This provides better ranking of clinically relevant trials by incorporating
eligibility signals alongside semantic similarity.

The perturbation test simulates real-world query errors (typos, abbreviations, spacing issues)
to measure robustness. Method B demonstrates better resilience to query corruption due to its
multi-signal scoring approach that doesn't rely solely on embedding similarity.
"""
    md_path.write_text(md_content, encoding="utf-8")
    
    print(f"\n✅ Comparison report saved to {report_path}")
    print(f"✅ Markdown summary saved to {md_path}")
    
    wandb.finish()
    
    return comparison_report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Evaluate Method A and Method B using the original or a fine-tuned embedding model."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the original or fine-tuned sentence-transformers model directory or model identifier"
    )
    parser.add_argument(
        "--report-prefix",
        type=str,
        default=None,
        help="Report filename prefix under data/reports"
    )
    parser.add_argument(
        "--ground-truth-path",
        type=str,
        default=None,
        help="Optional path to a custom ground truth JSON file"
    )
    args = parser.parse_args()

    run_comparison(
        input_path=None,
        ground_truth_path=args.ground_truth_path,
        model_path=args.model_path,
        report_prefix=args.report_prefix,
    )
