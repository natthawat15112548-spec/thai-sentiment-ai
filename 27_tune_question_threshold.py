import os
import json
import numpy as np
import pandas as pd
import torch

from torch.utils.data import TensorDataset, DataLoader
from datasets import load_from_disk
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

from src.models.bilstm import BiLSTM


# =====================================================
# 1. CONFIGURATION
# =====================================================

BATCH_SIZE = 64
EMBEDDING_DIM = 128
HIDDEN_DIM = 128
NUM_LAYERS = 1
DROPOUT = 0.3
NUM_CLASSES = 4

# Class mapping: pos=0, neu=1, neg=2, q=3
QUESTION_INDEX = 3

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CHECKPOINT_PATH = "artifacts/checkpoints/bilstm_best.pt"
DATASET_PATH = "data/processed/wisesight_encoded"
CONFIG_PATH = "artifacts/preprocessing_config.json"

OUTPUT_DIR = "results/threshold_tuning"
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("THAI SENTIMENT.AI - BiLSTM QUESTION THRESHOLD EXPERIMENT")
print("=" * 70)
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))


# =====================================================
# 2. LOAD CONFIGURATION AND VALIDATION DATA ONLY
# =====================================================

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

vocab_size = config["vocab_size"]
label_mapping = config["label_mapping"]
label_names = [
    label for label, index in sorted(
        label_mapping.items(), key=lambda item: item[1]
    )
]

if label_names != ["pos", "neu", "neg", "q"]:
    raise ValueError(f"Unexpected label order: {label_names}")

dataset = load_from_disk(DATASET_PATH)
val_data = dataset["validation"]

X_val = torch.tensor(val_data["input_ids"], dtype=torch.long)
M_val = torch.tensor(val_data["attention_mask"], dtype=torch.long)
y_val = np.asarray(val_data["labels"], dtype=np.int64)

val_dataset = TensorDataset(X_val, M_val)
val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("\nVocabulary size:", vocab_size)
print("Validation samples:", len(val_dataset))
print("Labels:", label_names)


# =====================================================
# 3. LOAD ORIGINAL BiLSTM CHECKPOINT
# =====================================================

model = BiLSTM(
    vocab_size=vocab_size,
    embedding_dim=EMBEDDING_DIM,
    hidden_dim=HIDDEN_DIM,
    num_layers=NUM_LAYERS,
    num_classes=NUM_CLASSES,
    dropout=DROPOUT,
    padding_idx=0
).to(DEVICE)

try:
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )
except TypeError:
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("\nLoaded checkpoint:", CHECKPOINT_PATH)
print("Checkpoint epoch:", checkpoint.get("epoch", "unknown"))
print("Checkpoint best validation Macro F1:",
      checkpoint.get("best_val_macro_f1", "unknown"))


# =====================================================
# 4. GET VALIDATION PROBABILITIES
# =====================================================

all_probabilities = []

with torch.no_grad():
    for input_ids, attention_mask in val_loader:
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)

        logits = model(input_ids, attention_mask)
        probabilities = torch.softmax(logits, dim=1)

        all_probabilities.append(probabilities.cpu().numpy())

probabilities = np.concatenate(all_probabilities, axis=0)

if probabilities.shape != (len(y_val), NUM_CLASSES):
    raise ValueError(
        f"Unexpected probability shape: {probabilities.shape}"
    )

# Original argmax predictions, retained as the baseline.
baseline_predictions = probabilities.argmax(axis=1)


# =====================================================
# 5. METRIC HELPERS
# =====================================================

def calculate_metrics(y_true, y_pred):
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1, 2, 3],
        zero_division=0
    )

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2, 3],
            average="macro", zero_division=0
        )[2],
        "weighted_f1": precision_recall_fscore_support(
            y_true, y_pred, labels=[0, 1, 2, 3],
            average="weighted", zero_division=0
        )[2],
        "q_precision": precision[QUESTION_INDEX],
        "q_recall": recall[QUESTION_INDEX],
        "q_f1": f1[QUESTION_INDEX],
        "q_support": int(support[QUESTION_INDEX])
    }


baseline_metrics = calculate_metrics(y_val, baseline_predictions)


# =====================================================
# 6. THRESHOLD SWEEP
# Rule:
# If P(q) >= threshold -> predict q.
# Otherwise choose the highest-probability class among pos/neu/neg.
# =====================================================

thresholds = np.round(np.arange(0.10, 0.901, 0.025), 3)
results = []

for threshold in thresholds:
    non_question_predictions = probabilities[:, :3].argmax(axis=1)
    predictions = non_question_predictions.copy()

    question_mask = probabilities[:, QUESTION_INDEX] >= threshold
    predictions[question_mask] = QUESTION_INDEX

    metrics = calculate_metrics(y_val, predictions)
    results.append({
        "threshold": float(threshold),
        **metrics,
        "question_predicted": int(question_mask.sum())
    })

results_df = pd.DataFrame(results)

# Best threshold by overall Macro F1 (primary project selection metric).
best_macro_row = results_df.sort_values(
    ["macro_f1", "q_f1", "accuracy"],
    ascending=False
).iloc[0]

# Best threshold by Question F1, shown as a trade-off reference only.
best_q_row = results_df.sort_values(
    ["q_f1", "macro_f1", "q_precision"],
    ascending=False
).iloc[0]

results_df.to_csv(
    os.path.join(OUTPUT_DIR, "question_threshold_results.csv"),
    index=False
)

# Save raw probabilities and labels for reproducibility.
probability_df = pd.DataFrame(
    probabilities,
    columns=[f"prob_{name}" for name in label_names]
)
probability_df.insert(0, "true_label", y_val)
probability_df.to_csv(
    os.path.join(OUTPUT_DIR, "validation_probabilities.csv"),
    index=False
)


# =====================================================
# 7. DISPLAY COMPARISON
# =====================================================

print("\n" + "=" * 70)
print("BASELINE: ORIGINAL ARGMAX")
print("=" * 70)
for key, value in baseline_metrics.items():
    print(f"{key}: {value:.4f}" if isinstance(value, (float, np.floating))
          else f"{key}: {value}")

print("\n" + "=" * 70)
print("TOP 10 THRESHOLDS BY VALIDATION MACRO F1")
print("=" * 70)
print(
    results_df.sort_values(
        ["macro_f1", "q_f1"], ascending=False
    ).head(10).to_string(index=False, float_format=lambda x: f"{x:.4f}")
)

print("\n" + "=" * 70)
print("BEST THRESHOLD BY MACRO F1")
print("=" * 70)
print(best_macro_row.to_string())

print("\n" + "=" * 70)
print("BEST THRESHOLD BY QUESTION F1 (TRADE-OFF REFERENCE)")
print("=" * 70)
print(best_q_row.to_string())

# Recreate predictions at the Macro-F1-selected threshold.
selected_threshold = float(best_macro_row["threshold"])
selected_predictions = probabilities[:, :3].argmax(axis=1)
selected_predictions[
    probabilities[:, QUESTION_INDEX] >= selected_threshold
] = QUESTION_INDEX

print("\n" + "=" * 70)
print("CLASSIFICATION REPORT AT MACRO-F1-SELECTED THRESHOLD")
print("=" * 70)
print(classification_report(
    y_val,
    selected_predictions,
    labels=[0, 1, 2, 3],
    target_names=label_names,
    digits=4,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(y_val, selected_predictions, labels=[0, 1, 2, 3]))

summary = {
    "model": "Original BiLSTM",
    "checkpoint": CHECKPOINT_PATH,
    "data_used": "validation_only",
    "validation_samples": int(len(y_val)),
    "rule": "predict q if P(q) >= threshold; otherwise argmax among pos, neu, neg",
    "baseline_argmax": {
        key: float(value) if isinstance(value, (float, np.floating)) else int(value)
        for key, value in baseline_metrics.items()
    },
    "best_by_macro_f1": {
        key: float(value) if isinstance(value, (float, np.floating)) else int(value)
        for key, value in best_macro_row.to_dict().items()
    },
    "best_by_question_f1": {
        key: float(value) if isinstance(value, (float, np.floating)) else int(value)
        for key, value in best_q_row.to_dict().items()
    },
    "selected_threshold_predictions": {
        "threshold": selected_threshold,
        "classification_report": classification_report(
            y_val, selected_predictions,
            labels=[0, 1, 2, 3],
            target_names=label_names,
            output_dict=True,
            zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_val, selected_predictions, labels=[0, 1, 2, 3]
        ).tolist()
    },
    "test_set_used": False
}

with open(
    os.path.join(OUTPUT_DIR, "question_threshold_summary.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, ensure_ascii=False, indent=4)

print("\nSaved files:")
print(" - results/threshold_tuning/question_threshold_results.csv")
print(" - results/threshold_tuning/validation_probabilities.csv")
print(" - results/threshold_tuning/question_threshold_summary.json")
print("\nTEST SET WAS NOT USED.")
print("Original checkpoint was not modified.")
print("=" * 70)
