# Method Comparison Report

## Method A: Baseline Semantic Retrieval
- Precision@10: 0.0683
- Recall@10: 0.3300
- NDCG@10: 0.2186
- MRR: 0.1836
- Found Relevant: 99 / 300

## Method B: Hybrid Eligibility-Aware Reranking
- Precision@10: 0.0967
- Recall@10: 0.4667
- NDCG@10: 0.3017
- MRR: 0.2499
- Found Relevant: 140 / 300

## Improvement (Method B vs Method A)
- Precision Gain: +0.0284
- Recall Gain: +0.1367
- NDCG Gain: +0.0831
- MRR Gain: +0.0663

## Perturbation Analysis (Robustness Test)

### Method A Perturbation Results
- Original Precision@10: 0.0683
- Perturbed Precision@10: 0.0571
- Original Recall@10: 0.3300
- Perturbed Recall@10: 0.2765
- Original NDCG@10: 0.2186
- Perturbed NDCG@10: 0.1569
- Original MRR: 0.1836
- Perturbed MRR: 0.1212
- Original Found Relevant: 99 / 300
- Perturbed Found Relevant: 83 / 300

### Method B Perturbation Results
- Original Precision@10: 0.0967
- Perturbed Precision@10: 0.0954
- Original Recall@10: 0.4667
- Perturbed Recall@10: 0.4595
- Original NDCG@10: 0.3017
- Perturbed NDCG@10: 0.2699
- Original MRR: 0.2499
- Perturbed MRR: 0.2102
- Original Found Relevant: 140 / 300
- Perturbed Found Relevant: 138 / 300

## Robustness Change
- Method A Precision Drop: -0.0112
- Method A Recall Drop: -0.0535
- Method A NDCG Drop: -0.0617
- Method A MRR Drop: -0.0624
- Method B Precision Drop: -0.0013
- Method B Recall Drop: -0.0072
- Method B NDCG Drop: -0.0318
- Method B MRR Drop: -0.0397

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
to measure robustness. Method B demonstrates significantly better resilience to query corruption due to its
multi-signal scoring approach that doesn't rely solely on embedding similarity.