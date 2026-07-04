"""
Fine-tune sentence transformer on clinical trial data using contrastive learning.
Creates training pairs by:
- Positive pairs: Similar trials (high overlap in keywords/conditions)
- Hard negatives: Dissimilar trials in same condition category
"""

import argparse
import pandas as pd
import numpy as np
import torch
from sentence_transformers import SentenceTransformer, InputExample, losses
from sentence_transformers.sentence_transformer.evaluation import BaseEvaluator
from torch.utils.data import DataLoader
import wandb
from pathlib import Path
import os
import sys
from sklearn.model_selection import train_test_split
import json

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.paths import PROCESSED_DATA_DIR, MODEL_DIR

def compute_text_similarity(text1: str, text2: str) -> float:
    """Compute Jaccard similarity between two texts (simple baseline)."""
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    intersection = len(words1 & words2)
    union = len(words1 | words2)
    return intersection / union if union > 0 else 0.0


def create_training_pairs(df: pd.DataFrame, similarity_threshold=0.3):
    """
    Create positive and negative pairs for contrastive learning.
    
    Strategy:
    - Positive pairs: Trials with high text similarity OR same condition
    - Negative pairs: Trials with low text similarity AND different conditions
    """
    train_examples = []
    
    print(f"Creating training pairs from {len(df)} trials...")
    
    # Group by condition for easier negative sampling
    conditions = df['Condition'].value_counts()
    
    for idx, row in df.iterrows():
        query_text = row['Full_Text']
        query_condition = row['Condition']
        query_nct = row['NCTId']
        
        # Find positive examples (same condition or high similarity)
        same_condition = df[df['Condition'] == query_condition].copy()
        
        for _, pos_row in same_condition.iterrows():
            if pos_row['NCTId'] == query_nct:
                continue  # Skip self
            
            pos_text = pos_row['Full_Text']
            similarity = compute_text_similarity(query_text, pos_text)
            
            # Include if sufficient similarity or same condition
            if similarity > similarity_threshold or len(same_condition) < 5:
                train_examples.append(
                    InputExample(texts=[query_text, pos_text], label=1.0)
                )
        
        # Find negative examples (different condition)
        different_condition = df[df['Condition'] != query_condition]
        
        if len(different_condition) > 0:
            # Random sample 2-3 negatives per query
            neg_samples = different_condition.sample(n=min(3, len(different_condition)))
            
            for _, neg_row in neg_samples.iterrows():
                neg_text = neg_row['Full_Text']
                train_examples.append(
                    InputExample(texts=[query_text, neg_text], label=0.0)
                )
    
    print(f"Created {len(train_examples)} training examples")
    return train_examples


class ValidationLossEvaluator(BaseEvaluator):
    def __init__(self, val_examples: list[InputExample], batch_size: int = 16, name: str = "validation"):
        super().__init__()
        self.val_examples = val_examples
        self.batch_size = batch_size
        self.name = name
        self.greater_is_better = False
        self.primary_metric = "eval_loss"

    def __call__(self, model, output_path=None, epoch: int = -1, steps: int = -1):
        total_loss = 0.0
        num_batches = 0
        model.eval()
        with torch.no_grad():
            for batch_idx in range(0, len(self.val_examples), self.batch_size):
                batch = self.val_examples[batch_idx:batch_idx + self.batch_size]
                reps_a = encode_texts(model, [example.texts[0] for example in batch])
                reps_b = encode_texts(model, [example.texts[1] for example in batch])
                labels = torch.tensor([example.label for example in batch], device=model.device)
                cosine_scores = torch.nn.functional.cosine_similarity(reps_a, reps_b)
                loss = torch.nn.functional.mse_loss(cosine_scores, labels)
                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        return {"eval_loss": avg_loss}


def encode_texts(model: SentenceTransformer, texts: list[str]) -> torch.Tensor:
    return model.encode(texts, convert_to_tensor=True, device=model.device, show_progress_bar=False)


def evaluate_test_set(
    model_path: str,
    input_csv_path: str,
    batch_size: int = 16,
    similarity_threshold: float = 0.3,
):
    model = SentenceTransformer(model_path)
    df = pd.read_csv(input_csv_path).dropna(subset=["Full_Text", "Condition"])

    # Use the same split logic as finetune_model
    _, test_df = train_test_split(df, test_size=0.15, random_state=42, shuffle=True)
    test_examples = create_training_pairs(test_df, similarity_threshold=similarity_threshold)

    total_test_loss = 0.0
    num_batches = 0
    model.eval()
    with torch.no_grad():
        for batch_idx in range(0, len(test_examples), batch_size):
            batch = test_examples[batch_idx:batch_idx + batch_size]
            reps_a = encode_texts(model, [example.texts[0] for example in batch])
            reps_b = encode_texts(model, [example.texts[1] for example in batch])
            labels = torch.tensor([example.label for example in batch], device=model.device)
            cosine_scores = torch.nn.functional.cosine_similarity(reps_a, reps_b)
            loss = torch.nn.functional.mse_loss(cosine_scores, labels)
            total_test_loss += loss.item()
            num_batches += 1

    avg_test_loss = total_test_loss / num_batches if num_batches > 0 else 0.0
    print(f"Test Loss: {avg_test_loss:.4f}")
    return avg_test_loss


def finetune_model(
    input_csv_path: str,
    model_name: str = "pritamdeka/S-PubMedBert-MS-MARCO",
    output_dir: str = None,
    epochs: int = 3,
    batch_size: int = 16,
    warmup_steps: int = 100,
    use_wandb: bool = True,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
):
    """
    Fine-tune sentence transformer on clinical trial data with proper train/val/test split.
    
    Args:
        input_csv_path: Path to cleaned CSV with 'Full_Text' and 'Condition' columns
        model_name: Pre-trained model to fine-tune
        output_dir: Where to save the fine-tuned model
        epochs: Number of training epochs
        batch_size: Batch size for training
        warmup_steps: Number of warmup steps
        use_wandb: Whether to log to Weights & Biases
        train_ratio: Fraction of data for training (default 0.7 = 70%)
        val_ratio: Fraction of data for validation (default 0.15 = 15%)
        test_ratio: Fraction of data for testing (default 0.15 = 15%)
    
    Returns:
        dict with training results and model path
    """
    
    if output_dir is None:
        output_dir = str(MODEL_DIR / "finetuned_cardio_model")
    
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Initialize WandB
    if use_wandb:
        wandb.init(
            project="HeartMatch-ClinicalTrials",
            name="Fine-tune-S-PubMedBert-with-validation",
            config={
                "model": model_name,
                "epochs": epochs,
                "batch_size": batch_size,
                "warmup_steps": warmup_steps,
                "train_ratio": train_ratio,
                "val_ratio": val_ratio,
                "test_ratio": test_ratio,
            }
        )
    
    # Load data
    print(f"Loading data from {input_csv_path}...")
    df = pd.read_csv(input_csv_path)
    df = df.dropna(subset=['Full_Text', 'Condition'])
    print(f"Loaded {len(df)} trials")
    
    # ===== TRAIN/VAL/TEST SPLIT =====
    print("\n" + "="*60)
    print("SPLITTING DATA")
    print("="*60)
    
    # Note: Cannot use stratify because there are 5000+ unique conditions
    # with many appearing only once. Instead, use random split.
    
    # First split: train+val vs test
    train_val_df, test_df = train_test_split(
        df, 
        test_size=test_ratio,
        random_state=42,
        shuffle=True
    )
    
    # Second split: train vs val
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=val_ratio / (1 - test_ratio),  # Adjust ratio after first split
        random_state=42,
        shuffle=True
    )
    
    print(f"✅ Training set:   {len(train_df):,} trials ({100*len(train_df)/len(df):.1f}%)")
    print(f"✅ Validation set: {len(val_df):,} trials ({100*len(val_df)/len(df):.1f}%)")
    print(f"✅ Test set:       {len(test_df):,} trials ({100*len(test_df)/len(df):.1f}%)")
    
    if use_wandb:
        wandb.config.update({
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
        })
    
    # Create training pairs (ONLY from training set)
    print("\n" + "="*60)
    print("CREATING TRAINING PAIRS")
    print("="*60)
    train_examples = create_training_pairs(train_df, similarity_threshold=0.3)
    
    if len(train_examples) == 0:
        print("❌ No training examples created. Check your data.")
        return None
    
    # Create validation pairs (for monitoring)
    print("Creating validation pairs...")
    val_examples = create_training_pairs(val_df, similarity_threshold=0.3)
    print(f"✅ Created {len(val_examples)} validation examples")
    
    # Create DataLoaders
    train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=batch_size)
    
    # Create a validation evaluator for the built-in fit callback
    val_evaluator = ValidationLossEvaluator(val_examples, batch_size=batch_size)
    steps_per_epoch = len(train_dataloader)
    
    # Load model
    print("\n" + "="*60)
    print("LOADING & FINE-TUNING MODEL")
    print("="*60)
    print(f"Loading pre-trained model: {model_name}")
    model = SentenceTransformer(model_name)
    
    # Use ContrastiveLoss
    train_loss = losses.ContrastiveLoss(model)
    
    # Custom callback to track validation metrics
    class ValidationCallback:
        def __init__(self, wandb_enabled=False):
            self.wandb_enabled = wandb_enabled
            self.best_loss = float('inf')
            self.patience_counter = 0
            self.max_patience = 2  # Early stopping: stop if val loss doesn't improve for 2 epochs

        def __call__(self, val_loss, epoch, steps):
            """Called after each validation evaluation."""
            avg_val_loss = float(val_loss)
            print(f"\nEpoch {int(epoch)}: Validation Loss = {avg_val_loss:.4f}")

            if self.wandb_enabled:
                wandb.log({"val_loss": avg_val_loss, "epoch": epoch, "steps": steps})

            if avg_val_loss < self.best_loss:
                self.best_loss = avg_val_loss
                self.patience_counter = 0
                print(f"  ✅ Best validation loss improved to {avg_val_loss:.4f}")
            else:
                self.patience_counter += 1
                print(f"  ⚠️  Validation loss did not improve ({self.patience_counter}/{self.max_patience})")

                if self.patience_counter >= self.max_patience:
                    print(f"  🛑 Early stopping triggered after {epoch} epochs")
                    return False  # Stop training

    
    val_callback = ValidationCallback(wandb_enabled=use_wandb)
    
    # Fine-tune with validation callback
    print(f"Fine-tuning for up to {epochs} epochs with validation monitoring...")
    model.fit(
        train_objectives=[(train_dataloader, train_loss)],
        evaluator=val_evaluator,
        epochs=epochs,
        evaluation_steps=steps_per_epoch,
        warmup_steps=warmup_steps,
        show_progress_bar=True,
        checkpoint_save_total_limit=1,
        checkpoint_path=output_dir,
        callback=val_callback,
    )
    
    # Save model
    model.save(output_dir)
    print(f"\n✅ Fine-tuned model saved to {output_dir}")
    
    # ===== EVALUATE ON TEST SET =====
    print("\n" + "="*60)
    print("EVALUATING ON TEST SET")
    print("="*60)
    
    test_examples = create_training_pairs(test_df, similarity_threshold=0.3)
    
    # Process test examples manually in batches (avoid DataLoader collate issues)
    total_test_loss = 0
    num_batches = 0
    
    model.eval()
    with torch.no_grad():
        for batch_idx in range(0, len(test_examples), batch_size):
            batch = test_examples[batch_idx:batch_idx + batch_size]
            reps_a = encode_texts(model, [example.texts[0] for example in batch])
            reps_b = encode_texts(model, [example.texts[1] for example in batch])
            labels = torch.tensor([example.label for example in batch], device=model.device)
            cosine_scores = torch.nn.functional.cosine_similarity(reps_a, reps_b)
            loss = torch.nn.functional.mse_loss(cosine_scores, labels)
            
            total_test_loss += loss.item()
            num_batches += 1
    
    avg_test_loss = total_test_loss / num_batches if num_batches > 0 else 0
    print(f"Test Loss: {avg_test_loss:.4f}")
    
    results = {
        "model_path": output_dir,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "test_examples": len(test_examples),
        "test_loss": avg_test_loss,
    }
    
    if use_wandb:
        wandb.log({"test_loss": avg_test_loss, "model_saved_path": output_dir})
        wandb.finish()
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune or evaluate the sentence transformer model.")
    parser.add_argument("--evaluate-only", action="store_true", help="Skip training and evaluate only on the test split")
    parser.add_argument("--model-path", type=str, default=str(MODEL_DIR / "finetuned_cardio_model"), help="Path to the saved model")
    parser.add_argument("--epochs", type=int, default=3, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size")
    parser.add_argument("--no-wandb", action="store_true", help="Disable WandB logging")
    args = parser.parse_args()

    csv_path = PROCESSED_DATA_DIR / "cardio_trials_cleaned_final.csv"
    if not csv_path.exists():
        print(f"❌ Dataset not found at {csv_path}")
        print("Please run: python src/data/cleaner.py")
        exit(1)

    if args.evaluate_only:
        print("ℹ️  Running evaluation-only on test set")
        avg_test_loss = evaluate_test_set(
            model_path=args.model_path,
            input_csv_path=str(csv_path),
            batch_size=args.batch_size,
        )
        print(f"\n✅ Evaluation complete. Test loss: {avg_test_loss:.4f}")
        exit(0)

    results = finetune_model(
        input_csv_path=str(csv_path),
        model_name="pritamdeka/S-PubMedBert-MS-MARCO",
        output_dir=args.model_path,
        epochs=args.epochs,
        batch_size=args.batch_size,
        warmup_steps=100,
        use_wandb=not args.no_wandb,
    )

    if results:
        print(f"\n" + "="*60)
        print("✅ FINE-TUNING COMPLETE!")
        print("="*60)
        print(f"Model path: {results['model_path']}")
        print(f"Training examples: {results['train_examples']:,}")
        print(f"Validation examples: {results['val_examples']:,}")
        print(f"Test examples: {results['test_examples']:,}")
        print(f"Test loss: {results['test_loss']:.4f}")
        
        print(f"\n📝 Next steps:")
        print(f"  1. Evaluate: python src/features/finetune_embeddings.py --evaluate-only --model-path {results['model_path']}")
        print(f"  2. Switch:  python switch_model.py finetuned")
        print(f"  3. Regenerate: python src/features/build_embeddings.py")
