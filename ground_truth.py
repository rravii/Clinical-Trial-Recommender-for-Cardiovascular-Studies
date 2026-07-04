import json
import random
from pathlib import Path

import pandas as pd


def generate_cardio_ground_truth(csv_path, output_json, num_samples=300):
    """Generate a larger and more diverse set of patient-style ground-truth queries.

    The generator now defaults to 300 examples and accepts any value between 200 and 500.
    It samples across distinct conditions so the benchmark is more representative for
    evaluating both semantic retrieval and reranking.
    """
    if not 200 <= num_samples <= 500:
        raise ValueError("num_samples should be between 200 and 500")

    df = pd.read_csv(csv_path)
    df = df.dropna(subset=['NCTId', 'Condition']).copy()

    df['primary_condition'] = (
        df['Condition']
        .astype(str)
        .str.split(',')
        .str[0]
        .str.strip()
    )
    df = df[df['primary_condition'].str.len() > 0]

    if len(df) < num_samples:
        raise ValueError(f"Requested {num_samples} samples but only {len(df)} valid trials are available")

    sampled_rows = []
    remaining_df = df.copy()
    rng = random.Random(42)

    # Spread samples across unique conditions so the benchmark is more diverse.
    unique_conditions = list(remaining_df['primary_condition'].dropna().unique())
    rng.shuffle(unique_conditions)

    for condition in unique_conditions:
        condition_rows = remaining_df[remaining_df['primary_condition'] == condition]
        if condition_rows.empty:
            continue
        chosen = condition_rows.sample(n=1, random_state=rng.randint(0, 10_000))
        sampled_rows.append(chosen)
        remaining_df = remaining_df.drop(index=chosen.index)
        if len(sampled_rows) >= num_samples:
            break

    if len(sampled_rows) < num_samples:
        extra_rows = remaining_df.sample(n=num_samples - len(sampled_rows), random_state=42)
        sampled_rows.append(extra_rows)

    sampled_df = pd.concat(sampled_rows, axis=0).drop_duplicates(subset=['NCTId'])
    if len(sampled_df) < num_samples:
        extra_rows = df[~df['NCTId'].isin(sampled_df['NCTId'])].sample(n=num_samples - len(sampled_df), random_state=42)
        sampled_df = pd.concat([sampled_df, extra_rows], axis=0)

    ground_truth = []
    for _, row in sampled_df.iterrows():
        min_age = row['MinAge_Float'] if pd.notna(row['MinAge_Float']) else 18.0
        max_age = row['MaxAge_Float'] if pd.notna(row['MaxAge_Float']) else 80.0
        max_age = min(max_age, 100.0)

        patient_age = int(rng.uniform(min_age, max_age))

        trial_sex = str(row['Sex'])
        if trial_sex.lower() == 'all' or trial_sex == 'nan':
            patient_sex = rng.choice(['Male', 'Female'])
        else:
            patient_sex = trial_sex

        primary_condition = str(row['primary_condition']).strip()

        query_text = (
            f"A {patient_age}-year-old {patient_sex} patient recently diagnosed with {primary_condition} "
            f"is looking for relevant clinical trials."
        )

        ground_truth.append({
            "query_text": query_text,
            "expected_trial_id": row['NCTId'],
            "patient_filters": {
                "age": patient_age,
                "sex": patient_sex,
                "condition": primary_condition,
            },
        })

    output_path = Path(output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as handle:
        json.dump(ground_truth, handle, indent=4)

    print(f"Successfully generated {len(ground_truth)} ground truth records in {output_path}")


if __name__ == "__main__":
    generate_cardio_ground_truth(
        csv_path='data/processed/cardio_trials_cleaned_final.csv',
        output_json='data/ground_truth.json',
        num_samples=300,
    )