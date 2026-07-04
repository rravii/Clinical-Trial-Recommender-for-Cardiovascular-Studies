import os
import re
import sys

import pandas as pd

# Get the absolute path of the 'heartmatch_recommender' directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Add it to Python's path
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data.data_quality import build_quality_report
from src.paths import PROCESSED_DIR, RAW_DIR, ensure_data_directories

def extract_age_precise(age_str):
    """Converts varying age string units into fractional years."""
    if pd.isna(age_str) or str(age_str).strip() == '':
        return 0.0
    
    age_str = str(age_str).lower()
    match = re.search(r'\d+', age_str)
    
    if not match:
        return 0.0
        
    val = float(match.group())
    
    if 'day' in age_str:
        return round(val / 365.25, 3)
    elif 'week' in age_str:
        return round(val / 52.14, 3)
    elif 'month' in age_str:
        return round(val / 12.0, 3)
    elif 'minute' in age_str or 'hour' in age_str:
        return 0.001
        
    return val

def clean_medical_text(text):
    """Removes markdown artifacts and standardizes whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r'[\n\r]+', ' ', text)
    text = re.sub(r'[*•\-]', ' ', text)
    text = re.sub(r'\\', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def build_search_text(row):
    """Create a richer text block for semantic retrieval using the most informative fields."""
    title = clean_medical_text(row.get('Title', ''))
    condition = clean_medical_text(row.get('Condition', ''))
    intervention = clean_medical_text(row.get('Intervention', ''))
    summary = clean_medical_text(row.get('Summary', ''))
    criteria = clean_medical_text(row.get('Criteria', ''))

    parts = [part for part in [title, condition, intervention, summary, criteria] if part]
    return ". ".join(parts)


def run_cleaning_pipeline(input_path, output_path):
    print("Loading raw data...")
    df = pd.read_csv(input_path)
    
    # Impute Missing Values
    df['Phase'] = df['Phase'].fillna('UNKNOWN')
    df['Intervention'] = df['Intervention'].fillna('No Intervention Listed')
    df = df.dropna(subset=['Criteria', 'Summary', 'Title'])
    
    # Standardize Age
    df['MinAge_Float'] = df['MinAge'].apply(extract_age_precise)
    df['MaxAge_Float'] = df['MaxAge'].apply(
        lambda x: extract_age_precise(x) if pd.notna(x) and str(x).strip() != '' else 150.0
    )
    
    # Clean Text and Engineer Feature
    print("Cleaning text fields...")
    df['Criteria_Clean'] = df['Criteria'].apply(clean_medical_text)
    df['Summary_Clean'] = df['Summary'].apply(clean_medical_text)
    df['Full_Text'] = df.apply(build_search_text, axis=1)
    
    df.to_csv(output_path, index=False)
    build_quality_report(output_path)
    print(f"Success! Cleaned dataset saved to: {output_path}")

if __name__ == "__main__":
    ensure_data_directories()
    input_file = str(RAW_DIR / 'cardio_trials_raw_flatten.csv')
    output_file = str(PROCESSED_DIR / 'cardio_trials_cleaned_final.csv')
    
    run_cleaning_pipeline(input_file, output_file)