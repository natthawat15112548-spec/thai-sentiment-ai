
import os
import json
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support
)

from src.models.textcnn import TextCNN


# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 42
BATCH_SIZE = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.0001
EPOCHS = 10
PATIENCE = 3

EMBEDDING_DIM = 128
NUM_FILTERS = 100
KERNEL_SIZES = (2, 3, 4)
DROPOUT = 0.3
NUM_CLASSES = 4

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("=" * 65)
print("THAI SENTIMENT.AI - TEXTCNN TRAINING")
print("=" * 65)

print("Device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =====================================================
# 2. LOAD CONFIGURATION
# =====================================================

with open(
    "artifacts/preprocessing_config.json",
    "r",
    encoding="utf-8"
) as file:
    config = json.load(file)

vocab_size = config["vocab_size"]

label_mapping = config["label_mapping"]

label_names = [
    label
    for label, index in sorted(
        label_mapping.items(),
        key=lambda item: item[1]
    )
]

print("\nVocabulary size:", vocab_size)
print("Labels:", label_names)


# =====================================================
# 3. LOAD TRAIN AND VALIDATION ONLY
# =====================================================

dataset = load_from_disk(
    "data/processed/wisesight_encoded"
)

train_data = dataset["train"]
val_data = dataset["validation"]

print("\nTrain samples:", len(train_data))
print("Validation samples:", len(val_data))

X_train = torch.tensor(
    train_data["input_ids"],
    dtype=torch.long
)

M_train = torch.tensor(
    train_data["attention_mask"],
    dtype=torch.long
)

y_train = torch.tensor(
    train_data["labels"],
    dtype=torch.long
)

X_val = torch.tensor(
    val_data["input_ids"],
    dtype=torch.long
)

M_val = torch.tensor(
    val_data["attention_mask"],
    dtype=torch.long
)

y_val = torch.tensor(
    val_data["labels"],
    dtype=torch.long
)

train_dataset = TensorDataset(
    X_train,
    M_train,
    y_train
)

val_dataset = TensorDataset(
    X_val,
    M_val,
    y_val
)

generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    generator=generator,
    pin_memory=(DEVICE.type == "cuda")
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)


# =====================================================
# 4. INITIALIZE TEXTCNN
# =====================================================

model = TextCNN(
    vocab_size=vocab_size,
    embedding_dim=EMBEDDING_DIM,
    num_filters=NUM_FILTERS,
    kernel_sizes=KERNEL_SIZES,
    num_classes=NUM_CLASSES,
    dropout=DROPOUT,
    padding_idx=0
).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=WEIGHT_DECAY
)

print("\nTextCNN initialized successfully.")

print(
    "Model parameters:",
    sum(p.numel() for p in model.parameters())
)


# =====================================================
# 5. TRAINING FUNCTION
# =====================================================

def train_one_epoch(model, loader):

    model.train()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    for input_ids, attention_mask, labels in loader:

        input_ids = input_ids.to(
            DEVICE,
            non_blocking=True
        )

        attention_mask = attention_mask.to(
            DEVICE,
            non_blocking=True
        )

        labels = labels.to(
            DEVICE,
            non_blocking=True
        )

        optimizer.zero_grad(set_to_none=True)

        logits = model(
            input_ids,
            attention_mask
        )

        loss = criterion(logits, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = torch.argmax(
            logits,
            dim=1
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    macro_f1 = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3],
        average="macro",
        zero_division=0
    )[2]

    weighted_f1 = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3],
        average="weighted",
        zero_division=0
    )[2]

    return (
        average_loss,
        accuracy,
        macro_f1,
        weighted_f1
    )


# =====================================================
# 6. VALIDATION FUNCTION
# =====================================================

def evaluate(model, loader):

    model.eval()

    total_loss = 0.0
    all_predictions = []
    all_labels = []

    with torch.no_grad():

        for input_ids, attention_mask, labels in loader:

            input_ids = input_ids.to(
                DEVICE,
                non_blocking=True
            )

            attention_mask = attention_mask.to(
                DEVICE,
                non_blocking=True
            )

            labels = labels.to(
                DEVICE,
                non_blocking=True
            )

            logits = model(
                input_ids,
                attention_mask
            )

            loss = criterion(logits, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(
                logits,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    average_loss = total_loss / len(loader.dataset)

    accuracy = accuracy_score(
        all_labels,
        all_predictions
    )

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            all_labels,
            all_predictions,
            labels=[0, 1, 2, 3],
            average="macro",
            zero_division=0
        )
    )

    weighted_f1 = precision_recall_fscore_support(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3],
        average="weighted",
        zero_division=0
    )[2]

    return {
        "loss": average_loss,
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


# =====================================================
# 7. TRAINING LOOP
# =====================================================

os.makedirs(
    "artifacts/checkpoints",
    exist_ok=True
)

os.makedirs(
    "results/training",
    exist_ok=True
)

best_macro_f1 = -1.0
best_epoch = 0
epochs_without_improvement = 0

history = []

checkpoint_path = (
    "artifacts/checkpoints/textcnn_best.pt"
)

print("\nStarting TextCNN training...")
print("=" * 65)

for epoch in range(1, EPOCHS + 1):

    (
        train_loss,
        train_acc,
        train_f1,
        train_weighted_f1
    ) = train_one_epoch(model, train_loader)

    val_metrics = evaluate(model, val_loader)

    improved = (
        val_metrics["macro_f1"] > best_macro_f1
    )

    if improved:

        best_macro_f1 = val_metrics["macro_f1"]
        best_epoch = epoch
        epochs_without_improvement = 0

        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_val_macro_f1": best_macro_f1,
                "config": {
                    "seed": SEED,
                    "batch_size": BATCH_SIZE,
                    "learning_rate": LEARNING_RATE,
                    "weight_decay": WEIGHT_DECAY,
                    "embedding_dim": EMBEDDING_DIM,
                    "num_filters": NUM_FILTERS,
                    "kernel_sizes": list(KERNEL_SIZES),
                    "dropout": DROPOUT,
                    "max_len": config["max_len"],
                    "vocab_size": vocab_size
                }
            },
            checkpoint_path
        )

    else:
        epochs_without_improvement += 1

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "train_accuracy": train_acc,
        "train_macro_f1": train_f1,
        "train_weighted_f1": train_weighted_f1,
        "val_loss": val_metrics["loss"],
        "val_accuracy": val_metrics["accuracy"],
        "val_precision_macro": val_metrics["precision_macro"],
        "val_recall_macro": val_metrics["recall_macro"],
        "val_macro_f1": val_metrics["macro_f1"],
        "val_weighted_f1": val_metrics["weighted_f1"],
        "best_checkpoint": improved
    }

    history.append(row)

    print(f"\nEpoch [{epoch}/{EPOCHS}]")

    print(
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_acc:.4f} | "
        f"Train Macro F1: {train_f1:.4f}"
    )

    print(
        f"Val Loss: {val_metrics['loss']:.4f} | "
        f"Val Acc: {val_metrics['accuracy']:.4f} | "
        f"Val Macro F1: {val_metrics['macro_f1']:.4f} | "
        f"Val Weighted F1: {val_metrics['weighted_f1']:.4f}"
    )

    if improved:
        print(
            "Checkpoint: SAVED "
            "(Best Validation Macro F1)"
        )
    else:
        print(
            "No improvement:",
            epochs_without_improvement,
            "/",
            PATIENCE
        )

    if epochs_without_improvement >= PATIENCE:
        print("\nEarly stopping triggered.")
        break


# =====================================================
# 8. SAVE TRAINING HISTORY
# =====================================================

history_df = pd.DataFrame(history)

history_df.to_csv(
    "results/training/textcnn_history.csv",
    index=False
)

summary = {
    "model": "TextCNN",
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_macro_f1,
    "epochs_completed": len(history),
    "checkpoint": checkpoint_path,
    "hyperparameters": {
        "seed": SEED,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "embedding_dim": EMBEDDING_DIM,
        "num_filters": NUM_FILTERS,
        "kernel_sizes": list(KERNEL_SIZES),
        "dropout": DROPOUT,
        "max_epochs": EPOCHS,
        "patience": PATIENCE,
        "loss": "CrossEntropyLoss",
        "optimizer": "AdamW"
    }
}

with open(
    "results/training/textcnn_summary.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        summary,
        file,
        ensure_ascii=False,
        indent=4
    )


# =====================================================
# 9. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 65)
print("TEXTCNN TRAINING COMPLETED")
print("=" * 65)

print("Best Epoch:", best_epoch)

print(
    "Best Validation Macro F1:",
    round(best_macro_f1, 4)
)

print("Epochs Completed:", len(history))

print("\nSaved files:")
print("Checkpoint:", checkpoint_path)
print("History: results/training/textcnn_history.csv")
print("Summary: results/training/textcnn_summary.json")

print("\nTEST SET WAS NOT USED.")
print("=" * 65)
