# HeartMatch: A Clinical-Trial Recommender for Cardiovascular Studies

## Overview
HeartMatch is an end-to-end clinical-trial recommender system designed to match patient profiles (incorporating conditions, age, sex, and medical history) to relevant cardiovascular clinical studies. By utilizing domain-adapted sentence embeddings and an eligibility-aware ranking system, HeartMatch streamlines the process of finding appropriate, active studies from ClinicalTrials.gov.

## Data Extraction & Pipeline
- **Source Dataset:** Sourced 8,063 real-world clinical trial records directly from ClinicalTrials.gov.
- **Features Extracted:** Collected 12 specific fields per record, including Trial ID, Title, Summary, Condition, Intervention, and Eligibility Criteria (such as Min/Max Age and Sex).
- **Data Processing:** Resolved nested JSON lists by flattening the data (3D to 2D) and handled delimiter parsing issues caused by complex medical text and commas.
- **Rich Text Representation:** Concatenated the Title, Condition, Intervention, Summary, and Criteria into a single `Full_Text` field to optimize embedding quality and downstream recommendations.

## Modeling & Embeddings
- **Base Model:** Utilized `pritamdeka/S-PubMedBert-MS-MARCO`. The PubMedBERT base provides foundational biomedical language understanding, while the MS-MARCO fine-tuning teaches the model query-to-document matching.
- **Fine-Tuned Model:** Domain-adapted specifically to cardiovascular trial language and eligibility criteria using contrastive loss.
- **Vector Storage:** Embeddings are stored in ChromaDB to enable fast, nearest-vector retrieval at query time.

## Retrieval Methodologies
The project evaluates two distinct recommendation approaches:

### Method A: Baseline Semantic Retrieval
Uses pure sentence-transformer embeddings to calculate the similarity between the encoded patient query and the trial text.

- **Scoring Formula:** $semantic\_score = \frac{1}{1 + distance}$.
- **Limitations:** Relies exclusively on embedding similarity. It does not explicitly weigh crucial clinical keywords or strict age/sex eligibility constraints.

### Method B: Hybrid Eligibility-Aware Reranking (Proposed Solution)
Retrieves an initial candidate pool using semantic search, then reranks them using multiple weighted signals to ensure clinical viability.

- **Score Weights:**
  - Semantic Similarity: 60%
  - BM25 Lexical Match: 20%
  - Metadata Keyword Hits: 12%
  - Age Eligibility Bonus: 4%
  - Sex Eligibility Bonus: 4%

## Training & Evaluation Metrics

### Fine-Tuning Loss
The embedding model was fine-tuned using a 70/15/15 data split (Train/Val/Test). Early stopping was applied by monitoring the validation loss.

- **Epoch 1:** Validation Loss: 0.0482 | Training Loss: 0.000575
- **Epoch 2:** Validation Loss: 0.0343 | Training Loss: 0.0001915
- **Epoch 3:** Validation Loss: 0.0342 | Training Loss: 0.0001006
- **Final Test Loss:** 0.0359

### Performance & Robustness
Before fine-tuning, Method B significantly outperformed Method A across all metrics, showing a **+41.5% improvement in Precision@10**. After fine-tuning, both approaches saw gains (Method A gained 22-25%; Method B gained 7-8%), with Method B remaining the dominant pipeline.

Below are the evaluation metrics for the **Fine-Tuned Models** under normal conditions and perturbed query conditions (testing robustness against missing spaces, spelling mistakes, and word abbreviations):

| Metric | Method A (Original) | Method A (Perturbed) | Method B (Original) | Method B (Perturbed) |
| --- | ---: | ---: | ---: | ---: |
| Precision@10 | 0.0854 | 0.0742 | 0.1041 | 0.1028 |
| Recall@10 | 0.4133 | 0.3598 | 0.5033 | 0.4961 |
| NDCG@10 | 0.2671 | 0.2054 | 0.3234 | 0.2916 |
| MRR | 0.2218 | 0.1594 | 0.2675 | 0.2278 |

## What this project does
- Extracts trial metadata from the ClinicalTrials.gov API.
- Cleans and normalizes biomedical text, trial criteria, and age fields.
- Builds semantic embeddings with SentenceTransformers and stores them in ChromaDB.
- Implements two recommender methods:
  - **Method A:** Baseline semantic retrieval using embeddings + age/sex filters.
  - **Method B:** Hybrid reranking using embeddings, BM25-style text overlap, metadata keyword hits, and eligibility bonuses.
- Provides an interactive Streamlit UI to run both methods and compare results.
- Includes multiple evaluation scripts:
  - TF-IDF baseline tuning with Optuna.
  - Method A vs Method B comparison with ground-truth queries and perturbation robustness analysis.
  - Standalone fine-tuned model evaluation using ground truth retrieval metrics.
- Logs experiment metadata and metrics with Weights & Biases.

## How the project was built
1. **Data collection**
   - `src/data/scraper.py` downloads cardiovascular trial records from ClinicalTrials.gov.
   - The raw output is flattened and saved as `data/raw/cardio_trials_raw_flatten.csv`.

2. **Data cleaning**
   - `src/data/cleaner.py` cleans text fields, removes formatting noise, and standardizes eligibility data.
   - It converts age strings like `18 years` or `6 months` into numeric years.
   - It builds a combined `Full_Text` field used for semantic embedding.
   - `Unknown` added to Phase whose value was null.

3. **Embedding generation**
   - `src/features/build_embeddings.py` loads the cleaned trial CSV and encodes `Full_Text` using a SentenceTransformer.
   - Embeddings are stored in a ChromaDB collection, along with metadata such as age ranges, sex, phase, and title.
   - The script can be run with a pretrained or fine-tuned model.

4. **Recommender architecture**
   - `src/recommenders/method_a/baseline.py` performs Method A retrieval:
     - queries ChromaDB using semantic embeddings
     - filters candidates by age and sex
     - uses semantic similarity as the final score
   - `src/recommenders/method_b/hybrid.py` performs Method B retrieval:
     - retrieves a larger candidate set from ChromaDB
     - applies BM25-style lexical scoring over candidate documents
     - computes metadata keyword overlap from title/intervention/phase
     - applies eligibility bonuses for age and sex matches
     - optionally reranks top candidates with a CrossEncoder
   - `src/recommenders/shared.py` contains shared utilities for text normalization, tokenization, BM25 scoring, and eligibility checks.

5. **Evaluation**
   - `src/models/evaluate.py` runs a TF-IDF baseline, tunes TF-IDF hyperparameters with Optuna, and evaluates query robustness by perturbing input text.
   - `src/models/compare_methods.py` compares Method A and Method B using ground-truth queries and logs results to WandB.
   - `src/models/evaluate_finetuned.py` is a standalone evaluation script for directly comparing an original model vs fine-tuned model on retrieval metrics using `data/ground_truth.json`.
   - `src/models/evaluation_utils.py` loads ground-truth query data and maps relevancy labels for evaluation.

6. **Interactive app**
   - `app.py` exposes the recommender in Streamlit.
   - Users can select between Method A and Method B, choose pretrained or fine-tuned embeddings, and enable optional cross-encoder reranking.
   - Results are shown with normalized score badges and links to ClinicalTrials.gov.

## Files and scripts
- `app.py` — Streamlit user interface and retrieval entrypoint.
- `src/data/scraper.py` — API extraction from ClinicalTrials.gov.
- `src/data/cleaner.py` — raw data cleaning and feature construction.
- `src/features/build_embeddings.py` — embedding generation and ChromaDB ingestion.
- `src/recommenders/shared.py` — shared scoring functions and eligibility utilities.
- `src/recommenders/method_a/baseline.py` — baseline semantic retrieval method.
- `src/recommenders/method_b/hybrid.py` — hybrid reranking method with eligibility signals.
- `src/models/evaluate.py` — TF-IDF baseline evaluation, Optuna tuning, and perturbation tests.
- `src/models/compare_methods.py` — method comparison and robustness evaluation.
- `src/models/evaluate_finetuned.py` — fine-tuned model retrieval evaluation.
- `src/models/evaluation_utils.py` — ground truth query loader and mapper.
- `src/paths.py` — repository paths and directory creation helpers.


## Recommended run order
1. `python src/data/scraper.py`
2. `python src/data/cleaner.py`
3. `python src/features/build_embeddings.py --model-name pritamdeka/S-PubMedBert-MS-MARCO --collection-name heartmatch_trials`
4. `python src/models/evaluate.py`
5. `python src/models/compare_methods.py`
6. `streamlit run app.py`

## Project Presentation

[View the HeartMatch slide deck here](https://canva.link/6i7hrpswr7ah4a3)
