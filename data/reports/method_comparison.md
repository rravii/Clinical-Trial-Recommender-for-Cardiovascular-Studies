# Method Comparison Report

## Method A: Baseline Semantic Retrieval
- Precision@10: 0.0323
- Recall@10: 0.3233
- NDCG@10: 0.2134
- MRR: 0.1786
- Found Relevant: 97 / 300

## Method B: Hybrid Eligibility-Aware Reranking
- Precision@10: 0.0457
- Recall@10: 0.4567
- NDCG@10: 0.3215
- MRR: 0.2797
- Found Relevant: 137 / 300

## Improvement (Method B vs Method A)
- Precision Gain: +0.0133
- Recall Gain: +0.1333
- NDCG Gain: +0.1081
- MRR Gain: +0.1012

## Perturbation Analysis (Robustness Test)

### Method A Perturbation Results
- Original Precision@10: 0.0323
- Perturbed Precision@10: 0.0277
- Original Recall@10: 0.3233
- Perturbed Recall@10: 0.2767
- Original NDCG@10: 0.2134
- Perturbed NDCG@10: 0.1620
- Original MRR: 0.1786
- Perturbed MRR: 0.1270
- Original Found Relevant: 97 / 300
- Perturbed Found Relevant: 83 / 300

### Method B Perturbation Results
- Original Precision@10: 0.0457
- Perturbed Precision@10: 0.0437
- Original Recall@10: 0.4567
- Perturbed Recall@10: 0.4367
- Original NDCG@10: 0.3215
- Perturbed NDCG@10: 0.3156
- Original MRR: 0.2797
- Perturbed MRR: 0.2778
- Original Found Relevant: 137 / 300
- Perturbed Found Relevant: 131 / 300

## Robustness Change
- Method A Precision Drop: -0.0047
- Method A Recall Drop: -0.0467
- Method A NDCG Drop: -0.0514
- Method A MRR Drop: -0.0516
- Method B Precision Drop: -0.0020
- Method B Recall Drop: -0.0200
- Method B NDCG Drop: -0.0059
- Method B MRR Drop: -0.0019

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
