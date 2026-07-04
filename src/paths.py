from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_DATA_DIR = PROCESSED_DIR  # Alias for clarity
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
CHROMA_DIR = DATA_DIR / "chroma_db"
REPORTS_DIR = DATA_DIR / "reports"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_DIR = MODELS_DIR  # Alias for clarity
GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.json"


def ensure_data_directories() -> None:
    for directory in [RAW_DIR, PROCESSED_DIR, EMBEDDINGS_DIR, CHROMA_DIR, REPORTS_DIR, MODELS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)