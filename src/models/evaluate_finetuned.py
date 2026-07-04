"""
Compare original vs fine-tuned embeddings using retrieval metrics.
Evaluates on GROUND TRUTH queries (completely separate from fine-tuning data).

IMPORTANT: This uses ground_truth.json which contains independent validation queries.
It does NOT evaluate on training/validation/test sets used during fine-tuning.
This prevents overfitting detection and gives real-world performance estimates.
"""

import argparse
import pandas as pd
import numpy as np
import json
from sentence_transformers import SentenceTransformer
from pathlib import Path
import os
import sys
import chromadb

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.paths import PROCESSED_DATA_DIR, CHROMA_DIR, GROUND_TRUTH_PATH

def create_embeddings_for_eval(model, df, batch_size=32):
    """Generate embeddings using the provided model."""
    embeddings = model.encode(df['Full_Text'].tolist(), batch_size=batch_size, show_progress_bar=True)
    return embeddings


def evaluate_retrieval(
    model_name: str,
    embeddings: np.ndarray,
    df: pd.DataFrame,
    ground_truth_path: str,
    k: int = 10,
):
    """
    Evaluate retrieval quality using ground truth queries.
    
    Metrics:
    - Precision@k: % of returned trials that are relevant
    - Recall@k: % of relevant trials that were returned
    - NDCG@k: Normalized Discounted Cumulative Gain
    - MRR: Mean Reciprocal Rank
    """
    
    # Load ground truth (queries with relevant trial IDs)
    with open(ground_truth_path, 'r', encoding='utf-8') as f:
        ground_truth = json.load(f)
    
    model = SentenceTransformer(model_name)
    
    precision_scores = []
    recall_scores = []
    mrr_scores = []
    ndcg_scores = []
    
    print(f"Evaluating {len(ground_truth)} queries...")
    
    for query_data in ground_truth:
        query = (
            query_data.get('query')
            or query_data.get('patient_profile')
            or query_data.get('query_text')
            or query_data.get('text')
        )
        relevant_ids = query_data.get('relevant_trials')
        if not relevant_ids:
            relevant_ids = query_data.get('relevant_trial_ids')
        if not relevant_ids:
            relevant_ids = query_data.get('expected_trial_ids')
        if not relevant_ids:
            relevant_ids = query_data.get('expected_trial_id')

        if isinstance(relevant_ids, str):
            relevant_ids = [relevant_ids]

        relevant_ids = set(relevant_ids or [])

        if not query or len(relevant_ids) == 0:
            continue
        
        # Encode query
        query_embedding = model.encode(query)
        
        # Compute similarities
        similarities = np.dot(embeddings, query_embedding) / (
            np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top-k
        top_k_indices = np.argsort(similarities)[-k:][::-1]
        retrieved_ids = set(df.iloc[top_k_indices]['NCTId'].tolist())
        
        # Compute metrics
        true_positives = len(relevant_ids & retrieved_ids)
        
        # Precision@k
        precision = true_positives / k
        precision_scores.append(precision)
        
        # Recall@k
        recall = true_positives / len(relevant_ids)
        recall_scores.append(recall)
        
        # MRR (Mean Reciprocal Rank)
        mrr = 0
        for rank, idx in enumerate(top_k_indices, 1):
            if df.iloc[idx]['NCTId'] in relevant_ids:
                mrr = 1 / rank
                break
        mrr_scores.append(mrr)
        
        # NDCG@k
        dcg = 0
        for rank, idx in enumerate(top_k_indices, 1):
            if df.iloc[idx]['NCTId'] in relevant_ids:
                dcg += 1 / np.log2(rank + 1)
        
        ideal_dcg = sum(1 / np.log2(i + 1) for i in range(1, min(len(relevant_ids), k) + 1))
        ndcg = dcg / ideal_dcg if ideal_dcg > 0 else 0
        ndcg_scores.append(ndcg)
    
    results = {
        'model': model_name,
        'precision@10': np.mean(precision_scores),
        'recall@10': np.mean(recall_scores),
        'mrr': np.mean(mrr_scores),
        'ndcg@10': np.mean(ndcg_scores),
        'num_queries_evaluated': len(precision_scores),
    }
    
    return results


def compare_models(
    original_model_name: str = "pritamdeka/S-PubMedBert-MS-MARCO",
    finetuned_model_path: str = None,
):
    """
    Compare original vs fine-tuned model on retrieval tasks.
    
    CRITICAL: Evaluation uses ground_truth.json which is SEPARATE from the 
    train/validation/test splits used during fine-tuning.
    
    This ensures fair evaluation and prevents overfitting detection.
    """
    
    # Load data
    csv_path = PROCESSED_DATA_DIR / "cardio_trials_cleaned_final.csv"
    df = pd.read_csv(csv_path)
    df = df.fillna("")
    
    print("\n" + "="*60)
    print("RETRIEVAL EVALUATION SETUP")
    print("="*60)
    print(f"Loaded {len(df)} trials from {csv_path}")
    print(f"Using ground truth queries from: {GROUND_TRUTH_PATH}")
    print(f"\n📌 IMPORTANT: Ground truth queries are SEPARATE from fine-tuning data")
    print(f"   This prevents overfitting and gives real-world estimates")
    print("="*60 + "\n")
    
    # Evaluate original model
    print(f"Evaluating ORIGINAL model: {original_model_name}")
    original_model = SentenceTransformer(original_model_name)
    original_embeddings = create_embeddings_for_eval(original_model, df)
    original_results = evaluate_retrieval(
        original_model_name,
        original_embeddings,
        df,
        str(GROUND_TRUTH_PATH),
        k=10
    )
    
    print(f"\n📊 ORIGINAL MODEL RESULTS:")
    for metric, value in original_results.items():
        if metric != 'model':
            print(f"  {metric}: {value:.4f}")
    
    # Evaluate fine-tuned model (if provided)
    if finetuned_model_path:
        print("\n" + "="*60)
        print(f"Evaluating FINE-TUNED model: {finetuned_model_path}")
        print("="*60)
        finetuned_model = SentenceTransformer(finetuned_model_path)
        finetuned_embeddings = create_embeddings_for_eval(finetuned_model, df)
        finetuned_results = evaluate_retrieval(
            finetuned_model_path,
            finetuned_embeddings,
            df,
            str(GROUND_TRUTH_PATH),
            k=10
        )
        
        print(f"\n📊 FINE-TUNED MODEL RESULTS:")
        for metric, value in finetuned_results.items():
            if metric != 'model':
                print(f"  {metric}: {value:.4f}")
        
        # Compute improvements
        print("\n" + "="*60)
        print("IMPROVEMENT ANALYSIS")
        print("="*60)
        print("(Measured on ground truth queries - independent of fine-tuning data)\n")
        
        for metric in ['precision@10', 'recall@10', 'mrr', 'ndcg@10']:
            orig_val = original_results[metric]
            ft_val = finetuned_results[metric]
            improvement = ((ft_val - orig_val) / orig_val * 100) if orig_val > 0 else 0
            
            symbol = "📈" if improvement > 0 else "📉" if improvement < 0 else "➡️"
            print(f"{symbol} {metric:12} | Δ = {improvement:+.2f}%  ({orig_val:.4f} → {ft_val:.4f})")
    
    return original_results, finetuned_results if finetuned_model_path else None


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--finetuned-model",
        type=str,
        default=None,
        help="Path to fine-tuned model directory"
    )
    args = parser.parse_args()
    
    compare_models(finetuned_model_path=args.finetuned_model)
