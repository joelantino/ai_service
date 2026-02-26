"""
training/train_complaint.py
============================
Fine-tunes a BERT model (bert-base-uncased) for multi-class complaint
classification using HuggingFace Transformers Trainer API.

⚠️  This script is production-ready but resource-intensive.
    On CPU: ~20–60 min | Requires ~8 GB RAM.
    Recommended: GPU machine or cloud (Colab, AWS ml.g4dn).

Run ONCE when GPU/cloud resources are available:
    cd ai_service
    py training/train_complaint.py

Outputs:
    models/complaint_bert/          — Fine-tuned model + tokenizer
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)
import config
from core.logging_config import get_logger

logger = get_logger(__name__)

OUTPUT_DIR = config.COMPLAINT_MODEL_PATH
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Weighted loss to handle class imbalance
# ---------------------------------------------------------------------------
def compute_class_weights(labels: list[int]) -> list[float]:
    """Compute inverse-frequency class weights."""
    import numpy as np
    label_arr = np.array(labels)
    n_classes = len(config.COMPLAINT_LABELS)
    counts = np.bincount(label_arr, minlength=n_classes).astype(float)
    total = len(label_arr)
    # weight_i = total / (n_classes * count_i)
    weights = total / (n_classes * np.maximum(counts, 1))
    return weights.tolist()


# ---------------------------------------------------------------------------
# Custom Trainer with weighted cross-entropy loss
# ---------------------------------------------------------------------------
def build_weighted_trainer_class(class_weights):
    """Dynamically create a Trainer subclass with weighted loss."""
    import torch
    import torch.nn as nn
    from transformers import Trainer

    class WeightedLossTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.get("labels")
            outputs = model(**inputs)
            logits = outputs.get("logits")
            weights = torch.tensor(
                class_weights, dtype=torch.float32, device=logits.device
            )
            loss_fn = nn.CrossEntropyLoss(weight=weights)
            loss = loss_fn(logits, labels)
            return (loss, outputs) if return_outputs else loss

    return WeightedLossTrainer


# ---------------------------------------------------------------------------
# Metrics computation
# ---------------------------------------------------------------------------
def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, predictions)
    f1 = f1_score(labels, predictions, average="weighted", zero_division=0)
    return {"accuracy": round(acc, 4), "f1_weighted": round(f1, 4)}


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------
def train() -> None:
    logger.info("=" * 60)
    logger.info("Complaint Classification Model — BERT Fine-tuning")
    logger.info(f"  Base model     : {config.COMPLAINT_BASE_MODEL}")
    logger.info(f"  Model version  : {config.COMPLAINT_MODEL_VERSION}")
    logger.info(f"  Epochs         : {config.COMPLAINT_NUM_EPOCHS}")
    logger.info(f"  Batch size     : {config.COMPLAINT_BATCH_SIZE}")
    logger.info(f"  Learning rate  : {config.COMPLAINT_LEARNING_RATE}")
    logger.info(f"  Max length     : {config.COMPLAINT_MAX_LENGTH}")
    logger.info(f"  Output dir     : {OUTPUT_DIR}")
    logger.info("=" * 60)

    # -- Imports (deferred to avoid failures if deps not installed) --------
    try:
        import torch
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
            TrainingArguments,
            DataCollatorWithPadding,
        )
        from datasets import Dataset
    except ImportError as e:
        logger.error(
            f"Missing dependency: {e}\n"
            "Install with: pip install transformers torch datasets accelerate"
        )
        raise

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Device: {device}")

    # -- Load dataset ------------------------------------------------------
    dataset_path = config.COMPLAINT_DATASET_PATH
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            "Run: py training/generate_datasets.py"
        )

    df = pd.read_csv(dataset_path)
    logger.info(f"Loaded complaint dataset: {len(df)} rows")
    logger.info(f"Label distribution:\n{df['label'].value_counts().to_string()}")

    texts = df["text"].tolist()
    label_ids = df["label_id"].tolist()

    # -- Train/Validation split --------------------------------------------
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, label_ids, test_size=0.20, random_state=42, stratify=label_ids
    )
    logger.info(f"Train: {len(train_texts)} | Validation: {len(val_texts)}")

    # -- Tokenizer ---------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(config.COMPLAINT_BASE_MODEL)

    def tokenize_batch(texts_batch: list[str]) -> dict:
        return tokenizer(
            texts_batch,
            truncation=True,
            max_length=config.COMPLAINT_MAX_LENGTH,
            padding=False,  # DataCollatorWithPadding handles this
        )

    # -- Create HuggingFace Datasets ---------------------------------------
    train_encodings = tokenize_batch(train_texts)
    val_encodings = tokenize_batch(val_texts)

    train_dataset = Dataset.from_dict({
        "input_ids": train_encodings["input_ids"],
        "attention_mask": train_encodings["attention_mask"],
        "labels": train_labels,
    })
    val_dataset = Dataset.from_dict({
        "input_ids": val_encodings["input_ids"],
        "attention_mask": val_encodings["attention_mask"],
        "labels": val_labels,
    })

    # -- Model setup -------------------------------------------------------
    model = AutoModelForSequenceClassification.from_pretrained(
        config.COMPLAINT_BASE_MODEL,
        num_labels=len(config.COMPLAINT_LABELS),
        id2label=config.COMPLAINT_ID2LABEL,
        label2id=config.COMPLAINT_LABEL2ID,
    )
    model.to(device)

    # -- Class weights for imbalanced data ---------------------------------
    class_weights = compute_class_weights(train_labels)
    logger.info(f"Class weights: {dict(zip(config.COMPLAINT_LABELS, class_weights))}")

    WeightedLossTrainer = build_weighted_trainer_class(class_weights)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)  # still accepted in v5 data collator

    # -- Training arguments ------------------------------------------------
    # Use fp16 only on CUDA devices
    use_fp16 = (device == "cuda")

    training_args = TrainingArguments(
        output_dir=str(OUTPUT_DIR / "checkpoints"),
        num_train_epochs=config.COMPLAINT_NUM_EPOCHS,
        per_device_train_batch_size=config.COMPLAINT_BATCH_SIZE,
        per_device_eval_batch_size=config.COMPLAINT_BATCH_SIZE * 2,
        learning_rate=config.COMPLAINT_LEARNING_RATE,
        warmup_steps=config.COMPLAINT_WARMUP_STEPS,
        weight_decay=0.01,
        eval_strategy="epoch",          # transformers v5 renamed from evaluation_strategy
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_weighted",
        greater_is_better=True,
        fp16=use_fp16,
        logging_steps=10,
        logging_dir=str(OUTPUT_DIR / "logs"),
        report_to=[],                   # disable wandb/tensorboard (v5 prefers list)
        seed=42,
    )

    # -- Train -------------------------------------------------------------
    trainer = WeightedLossTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,     # transformers v5: replaced 'tokenizer' kwarg
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    logger.info("Starting training...")
    trainer.train()
    logger.info("Training finished.")

    # -- Final evaluation --------------------------------------------------
    logger.info("Running final evaluation on validation set...")
    val_preds_output = trainer.predict(val_dataset)
    val_preds = np.argmax(val_preds_output.predictions, axis=-1)
    val_true = val_labels

    acc = accuracy_score(val_true, val_preds)
    f1 = f1_score(val_true, val_preds, average="weighted", zero_division=0)
    report = classification_report(
        val_true, val_preds,
        target_names=config.COMPLAINT_LABELS,
        zero_division=0,
    )
    cm = confusion_matrix(val_true, val_preds)

    logger.info(f"\nFinal Accuracy : {acc:.4f}")
    logger.info(f"Weighted F1    : {f1:.4f}")
    logger.info(f"\n--- Classification Report ---\n{report}")
    logger.info(f"\n--- Confusion Matrix ---\n{cm}")

    # -- Save model + tokenizer --------------------------------------------
    # Save to the final output dir (not checkpoints)
    final_model_dir = OUTPUT_DIR
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    # Save a version marker
    version_file = final_model_dir / "model_version.txt"
    version_file.write_text(config.COMPLAINT_MODEL_VERSION)

    logger.info(f"✓ Fine-tuned model saved → {final_model_dir}")
    logger.info("BERT training complete.")


if __name__ == "__main__":
    train()
