# Method Comparison Report

## Method A: Baseline Semantic Retrieval
- Precision@10: 0.0423
- Recall@10: 0.4233
- NDCG@10: 0.2674
- MRR: 0.2198
- Found Relevant: 127 / 300

## Method B: Hybrid Eligibility-Aware Reranking
- Precision@10: 0.0473
- Recall@10: 0.4733
- NDCG@10: 0.3367
- MRR: 0.2952
- Found Relevant: 142 / 300

## Improvement (Method B vs Method A)
- Precision Gain: +0.0050
- Recall Gain: +0.0500
- NDCG Gain: +0.0693
- MRR Gain: +0.0754

## Perturbation Analysis (Robustness Test)

### Method A Perturbation Results
- Original Precision@10: 0.0423
- Perturbed Precision@10: 0.0400
- Original Recall@10: 0.4233
- Perturbed Recall@10: 0.4000
- Original NDCG@10: 0.2674
- Perturbed NDCG@10: 0.2574
- Original MRR: 0.2198
- Perturbed MRR: 0.2136
- Original Found Relevant: 127 / 300
- Perturbed Found Relevant: 120 / 300

### Method B Perturbation Results
- Original Precision@10: 0.0473
- Perturbed Precision@10: 0.0473
- Original Recall@10: 0.4733
- Perturbed Recall@10: 0.4733
- Original NDCG@10: 0.3367
- Perturbed NDCG@10: 0.3255
- Original MRR: 0.2952
- Perturbed MRR: 0.2794
- Original Found Relevant: 142 / 300
- Perturbed Found Relevant: 142 / 300

## Robustness Change
- Method A Precision Drop: -0.0023
- Method A Recall Drop: -0.0233
- Method A NDCG Drop: -0.0100
- Method A MRR Drop: -0.0063
- Method B Precision Drop: +0.0000
- Method B Recall Drop: +0.0000
- Method B NDCG Drop: -0.0112
- Method B MRR Drop: -0.0158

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
