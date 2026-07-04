# Method Comparison Report

## Method A: Baseline Semantic Retrieval
- Precision@10: 0.0854
- Recall@10: 0.4133
- NDCG@10: 0.2671
- MRR: 0.2218
- Found Relevant: 124 / 300

## Method B: Hybrid Eligibility-Aware Reranking
- Precision@10: 0.1041
- Recall@10: 0.5033
- NDCG@10: 0.3234
- MRR: 0.2675
- Found Relevant: 151 / 300

## Improvement (Method B vs Method A)
- Precision Gain: +0.0187
- Recall Gain: +0.0900
- NDCG Gain: +0.0563
- MRR Gain: +0.0457

## Perturbation Analysis (Robustness Test)

### Method A Perturbation Results
- Original Precision@10: 0.0854
- Perturbed Precision@10: 0.0742
- Original Recall@10: 0.4133
- Perturbed Recall@10: 0.3598
- Original NDCG@10: 0.2671
- Perturbed NDCG@10: 0.2054
- Original MRR: 0.2218
- Perturbed MRR: 0.1594
- Original Found Relevant: 124 / 300
- Perturbed Found Relevant: 108 / 300

### Method B Perturbation Results
- Original Precision@10: 0.1041
- Perturbed Precision@10: 0.1028
- Original Recall@10: 0.5033
- Perturbed Recall@10: 0.4961
- Original NDCG@10: 0.3234
- Perturbed NDCG@10: 0.2916
- Original MRR: 0.2675
- Perturbed MRR: 0.2278
- Original Found Relevant: 151 / 300
- Perturbed Found Relevant: 149 / 300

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