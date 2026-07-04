import argparse
import pandas as pd
import time
import wandb
import chromadb
from pathlib import Path
from sentence_transformers import SentenceTransformer

import os
import sys

# Get the absolute path of the 'heartmatch_recommender' directory
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))

# Add it to Python's path
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.paths import CHROMA_DIR, ensure_data_directories

def generate_and_log_embeddings(input_path, db_directory, model_name: str = "pritamdeka/S-PubMedBert-MS-MARCO", collection_name: str = "heartmatch_trials"):
    wandb.login()
    run = wandb.init(
        project="HeartMatch-ClinicalTrials",
        name=f"BioBERT-Chroma-Generation-{Path(collection_name).name}",
        config={
            "model_name": model_name,
            "collection_name": collection_name,
            "embedding_dimensions": 768,
            "framework": "SentenceTransformers",
            "batch_size": 32,
        },
    )

    df = pd.read_csv(input_path)
    # ChromaDB does not accept NaN values in metadata, so we fill them with empty strings
    df = df.fillna("")
    wandb.config.update({"total_trials_processed": len(df)})

    model = SentenceTransformer(model_name)
    start_time = time.time()

    # 1. Generate Embeddings (Your GPU handles this)
    embeddings = model.encode(df['Full_Text'].tolist(), batch_size=wandb.config.batch_size, show_progress_bar=True)

    # --- NEW VECTOR DB LOGIC ---
    print("Initializing ChromaDB...")
    client = chromadb.PersistentClient(path=db_directory)

    # Create or overwrite the collection
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass
    collection = client.create_collection(name=collection_name)
    
    print("Pushing data to Vector Database...")
    # Prepare metadata payloads for every trial
    metadatas = df[['MinAge_Float', 'MaxAge_Float', 'Sex', 'Phase', 'Title', 'Locations', 'Intervention', 'NCTId']].to_dict(orient='records')
    
    # Add to database in batches (ChromaDB has a max batch size of 5461)
    batch_size = 5000
    ids_list = df['NCTId'].tolist()
    embeddings_list = embeddings.tolist()
    documents_list = df['Full_Text'].tolist()
    
    for i in range(0, len(ids_list), batch_size):
        batch_end = min(i + batch_size, len(ids_list))
        print(f"Adding batch {i // batch_size + 1}: records {i} to {batch_end}")
        collection.add(
            ids=ids_list[i:batch_end],
            embeddings=embeddings_list[i:batch_end],
            documents=documents_list[i:batch_end],
            metadatas=metadatas[i:batch_end]
        )
    # ---------------------------
    
    execution_time = time.time() - start_time
    wandb.log({"execution_time_seconds": execution_time, "trials_per_second": len(df) / execution_time})
    wandb.finish()
    
    print(f"Database successfully built and saved to {db_directory} (collection={collection_name})")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate trial embeddings and store them in ChromaDB.")
    parser.add_argument(
        "--model-name",
        type=str,
        default="pritamdeka/S-PubMedBert-MS-MARCO",
        help="SentenceTransformer model name or local path to use for embedding generation.",
    )
    parser.add_argument(
        "--collection-name",
        type=str,
        default="heartmatch_trials",
        help="ChromaDB collection name to store the embeddings.",
    )
    parser.add_argument(
        "--input-path",
        type=str,
        default=str(CHROMA_DIR.parent / 'processed' / 'cardio_trials_cleaned_final.csv'),
        help="Path to the cleaned trial CSV input file.",
    )
    args = parser.parse_args()

    ensure_data_directories()
    generate_and_log_embeddings(
        input_path=args.input_path,
        db_directory=str(CHROMA_DIR),
        model_name=args.model_name,
        collection_name=args.collection_name,
    )