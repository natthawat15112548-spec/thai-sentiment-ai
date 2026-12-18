import os
import json
from collections import Counter

import numpy as np
import pandas as pd
import torch
from datasets import load_from_disk
from torch.utils.data import DataLoader, TensorDataset
from pythainlp.tokenize import word_tokenize
from sklearn.metrics import confusion_matrix, classification_report

from src.models.bilstm import BiLSTM


# =====================================================
# 1. CONFIGURATION
# =====================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64

DATASET_PATH = "data/processed/wisesight_encoded"
CONFIG_PATH = "artifacts/preprocessing_config.json"
CHECKPOINT_PATH = "artifacts/checkpoints/bilstm_best.pt"

OUTPUT_DIR = "results/error_analysis/question_deep_dive"
os.makedirs(OUTPUT_DIR, exist_ok=True)

LABEL_NAMES = ["pos", "neu", "neg", "q"]
LABEL_IDS = {name: idx for idx, name in enumerate(LABEL_NAMES)}
Q_ID = LABEL_IDS["q"]


# =====================================================
# 2. LOAD VALIDATION ONLY
# =====================================================

print("=" * 70)
print("THAI SENTIMENT.AI - QUESTION ERROR ANALYSIS")
print("=" * 70)
print("Device:", DEVICE)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))

with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

mapping = config["label_mapping"]
ordered_labels = [
    name for name, idx in sorted(mapping.items(), key=lambda x: x[1])
]
if ordered_labels != LABEL_NAMES:
    raise ValueError(f"Label mapping mismatch: {ordered_labels}")

dataset = load_from_disk(DATASET_PATH)
val_data = dataset["validation"]

required_columns = {"texts", "input_ids", "attention_mask", "labels"}
missing = required_columns - set(val_data.column_names)
if missing:
    raise ValueError(f"Validation data missing columns: {sorted(missing)}")

texts = list(val_data["texts"])
y_true = np.asarray(val_data["labels"], dtype=np.int64)

X_val = torch.tensor(val_data["input_ids"], dtype=torch.long)
M_val = torch.tensor(val_data["attention_mask"], dtype=torch.long)

loader = DataLoader(
    TensorDataset(X_val, M_val),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
    pin_memory=(DEVICE.type == "cuda")
)

print("\nValidation samples:", len(val_data))
print("Validation columns:", val_data.column_names)


# =====================================================
# 3. LOAD ORIGINAL MODEL CHECKPOINT
# =====================================================

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False
)
model_config = checkpoint["config"]

model = BiLSTM(
    vocab_size=model_config["vocab_size"],
    embedding_dim=model_config["embedding_dim"],
    hidden_dim=model_config["hidden_dim"],
    num_layers=model_config["num_layers"],
    num_classes=len(LABEL_NAMES),
    dropout=model_config["dropout"],
    padding_idx=config["padding_index"]
).to(DEVICE)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Loaded checkpoint:", CHECKPOINT_PATH)
print("Checkpoint epoch:", checkpoint["epoch"])


# =====================================================
# 4. PREDICT VALIDATION
# =====================================================

probability_batches = []
with torch.no_grad():
    for input_ids, attention_mask in loader:
        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)
        logits = model(input_ids, attention_mask)
        probability_batches.append(
            torch.softmax(logits, dim=1).cpu().numpy()
        )

probs = np.concatenate(probability_batches, axis=0)
y_pred = probs.argmax(axis=1)

if len(texts) != len(y_true) or len(y_true) != len(y_pred):
    raise RuntimeError("Validation row alignment check failed.")


# =====================================================
# 5. BUILD ROW-LEVEL ERROR TABLE
# =====================================================

rows = []
for i, (text, true_id, pred_id) in enumerate(zip(texts, y_true, y_pred)):
    row = {
        "validation_index": i,
        "text": text,
        "true_label": LABEL_NAMES[int(true_id)],
        "predicted_label": LABEL_NAMES[int(pred_id)],
        "is_correct": bool(true_id == pred_id),
        "predicted_confidence": float(probs[i, pred_id]),
        "q_probability": float(probs[i, Q_ID]),
        "true_label_probability": float(probs[i, true_id]),
    }
    for class_id, class_name in enumerate(LABEL_NAMES):
        row[f"prob_{class_name}"] = float(probs[i, class_id])
    rows.append(row)

detail_df = pd.DataFrame(rows)
errors_df = detail_df[~detail_df["is_correct"]].copy()

# Main error groups for Question class.
q_to_other = errors_df[errors_df["true_label"] == "q"].copy()
other_to_q = errors_df[errors_df["predicted_label"] == "q"].copy()
q_to_neu = errors_df[
    (errors_df["true_label"] == "q") &
    (errors_df["predicted_label"] == "neu")
].copy()
neu_to_q = errors_df[
    (errors_df["true_label"] == "neu") &
    (errors_df["predicted_label"] == "q")
].copy()


# =====================================================
# 6. CONFUSION COUNTS AND CLASSIFICATION REPORT
# =====================================================

cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2, 3])
cm_df = pd.DataFrame(
    cm,
    index=[f"true_{x}" for x in LABEL_NAMES],
    columns=[f"pred_{x}" for x in LABEL_NAMES]
)
cm_df.to_csv(os.path.join(OUTPUT_DIR, "question_confusion_matrix.csv"))

report = classification_report(
    y_true,
    y_pred,
    labels=[0, 1, 2, 3],
    target_names=LABEL_NAMES,
    output_dict=True,
    zero_division=0
)
pd.DataFrame(report).transpose().to_csv(
    os.path.join(OUTPUT_DIR, "validation_classification_report.csv")
)


# =====================================================
# 7. SAVE ERROR EXAMPLES
# =====================================================

detail_df.to_csv(
    os.path.join(OUTPUT_DIR, "all_validation_predictions.csv"),
    index=False,
    encoding="utf-8-sig"
)
errors_df.to_csv(
    os.path.join(OUTPUT_DIR, "all_validation_errors.csv"),
    index=False,
    encoding="utf-8-sig"
)
q_to_other.to_csv(
    os.path.join(OUTPUT_DIR, "true_question_misclassified.csv"),
    index=False,
    encoding="utf-8-sig"
)
other_to_q.to_csv(
    os.path.join(OUTPUT_DIR, "predicted_question_false_positives.csv"),
    index=False,
    encoding="utf-8-sig"
)
q_to_neu.to_csv(
    os.path.join(OUTPUT_DIR, "question_to_neutral.csv"),
    index=False,
    encoding="utf-8-sig"
)
neu_to_q.to_csv(
    os.path.join(OUTPUT_DIR, "neutral_to_question.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 8. TOKEN PATTERN EXPLORATION
# Exploratory only: these are frequent tokens, not proof of causes.
# =====================================================

def token_counter(frame):
    counter = Counter()
    for text in frame["text"].fillna("").astype(str):
        tokens = word_tokenize(
            text,
            engine="newmm",
            keep_whitespace=False
        )
        counter.update(token for token in tokens if token.strip())
    return counter

token_groups = {
    "true_q_correct": detail_df[
        (detail_df["true_label"] == "q") &
        (detail_df["is_correct"])
    ],
    "q_to_neu": q_to_neu,
    "q_to_other": q_to_other,
    "neu_to_q": neu_to_q,
    "all_true_neu": detail_df[detail_df["true_label"] == "neu"],
}

token_rows = []
for group_name, frame in token_groups.items():
    counts = token_counter(frame)
    for token, count in counts.most_common(50):
        token_rows.append({
            "group": group_name,
            "token": token,
            "count": count,
            "documents": len(frame)
        })

pd.DataFrame(token_rows).to_csv(
    os.path.join(OUTPUT_DIR, "question_token_patterns_top50.csv"),
    index=False,
    encoding="utf-8-sig"
)


# =====================================================
# 9. PRINT USEFUL CONSOLE SUMMARY AND EXAMPLES
# =====================================================

print("\n" + "=" * 70)
print("QUESTION ERROR SUMMARY")
print("=" * 70)
print("True Question samples:", int((y_true == Q_ID).sum()))
print("Question predicted:", int((y_pred == Q_ID).sum()))
print("Correct Question predictions:", int(
    ((y_true == Q_ID) & (y_pred == Q_ID)).sum()
))
print("Question -> Neutral:", len(q_to_neu))
print("Question -> Positive:", int(len(errors_df[
    (errors_df.true_label == "q") &
    (errors_df.predicted_label == "pos")
])))
print("Question -> Negative:", int(len(errors_df[
    (errors_df.true_label == "q") &
    (errors_df.predicted_label == "neg")
])))
print("Neutral -> Question:", len(neu_to_q))

print("\nConfusion Matrix (rows=true, columns=predicted):")
print(cm_df.to_string())

print("\n" + "=" * 70)
print("TRUE QUESTION MISCLASSIFIED - ALL EXAMPLES")
print("=" * 70)
if q_to_other.empty:
    print("No misclassified Question examples.")
else:
    for _, row in q_to_other.sort_values(
        "q_probability", ascending=False
    ).iterrows():
        print(
            f"\n[true=q -> pred={row['predicted_label']}] "
            f"P(q)={row['q_probability']:.4f} "
            f"P(pred)={row['predicted_confidence']:.4f}"
        )
        print("TEXT:", str(row["text"]).replace("\n", " "))

print("\n" + "=" * 70)
print("NEUTRAL PREDICTED AS QUESTION - TOP 20")
print("=" * 70)
if neu_to_q.empty:
    print("No Neutral -> Question errors.")
else:
    for _, row in neu_to_q.sort_values(
        "q_probability", ascending=False
    ).head(20).iterrows():
        print(
            f"\n[P(q)={row['q_probability']:.4f}] "
            f"P(pred)={row['predicted_confidence']:.4f}"
        )
        print("TEXT:", str(row["text"]).replace("\n", " "))

print("\n" + "=" * 70)
print("TOP TOKENS BY ERROR GROUP")
print("=" * 70)
token_df = pd.DataFrame(token_rows)
for group_name in token_groups:
    subset = token_df[token_df["group"] == group_name].head(15)
    print(f"\n[{group_name}]")
    if subset.empty:
        print("No samples.")
    else:
        print(", ".join(
            f"{row.token}({row['count']})"
            for _, row in subset.iterrows()
        ))

summary = {
    "model": "Original BiLSTM",
    "checkpoint": CHECKPOINT_PATH,
    "split": "validation_only",
    "validation_samples": int(len(y_true)),
    "true_question_samples": int((y_true == Q_ID).sum()),
    "predicted_question_samples": int((y_pred == Q_ID).sum()),
    "correct_question_predictions": int(
        ((y_true == Q_ID) & (y_pred == Q_ID)).sum()
    ),
    "question_to_neutral": int(len(q_to_neu)),
    "question_to_positive": int(len(errors_df[
        (errors_df.true_label == "q") &
        (errors_df.predicted_label == "pos")
    ])),
    "question_to_negative": int(len(errors_df[
        (errors_df.true_label == "q") &
        (errors_df.predicted_label == "neg")
    ])),
    "neutral_to_question": int(len(neu_to_q)),
    "test_set_used": False,
    "note": "Token frequencies are exploratory and do not establish causal features."
}

with open(
    os.path.join(OUTPUT_DIR, "question_error_analysis_summary.json"),
    "w",
    encoding="utf-8"
) as f:
    json.dump(summary, f, ensure_ascii=False, indent=4)

print("\nSaved outputs to:", OUTPUT_DIR)
print("- question_confusion_matrix.csv")
print("- validation_classification_report.csv")
print("- all_validation_predictions.csv")
print("- all_validation_errors.csv")
print("- true_question_misclassified.csv")
print("- predicted_question_false_positives.csv")
print("- question_to_neutral.csv")
print("- neutral_to_question.csv")
print("- question_token_patterns_top50.csv")
print("- question_error_analysis_summary.json")
print("\nTEST SET WAS NOT USED.")
print("Original checkpoint was not modified.")
print("=" * 70)
