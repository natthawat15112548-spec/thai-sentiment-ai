
import os
import json
import torch
import pandas as pd
import matplotlib.pyplot as plt

from datasets import load_from_disk
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

from src.models.textcnn import TextCNN


# 1. Configuration
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

BATCH_SIZE = 64

print("=" * 60)
print("TEXTCNN - VALIDATION EVALUATION")
print("=" * 60)


# 2. Load configuration
with open(
    "artifacts/preprocessing_config.json",
    "r",
    encoding="utf-8"
) as file:
    config = json.load(file)

label_mapping = config["label_mapping"]

label_names = [
    label
    for label, index in sorted(
        label_mapping.items(),
        key=lambda item: item[1]
    )
]


# 3. Load Validation only
dataset = load_from_disk(
    "data/processed/wisesight_encoded"
)

val_data = dataset["validation"]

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

val_dataset = TensorDataset(
    X_val,
    M_val,
    y_val
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# 4. Load best checkpoint
checkpoint_path = (
    "artifacts/checkpoints/textcnn_best.pt"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE
)

model = TextCNN(
    vocab_size=config["vocab_size"],
    embedding_dim=128,
    num_filters=100,
    kernel_sizes=(2, 3, 4),
    num_classes=4,
    dropout=0.3,
    padding_idx=0
).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("Device:", DEVICE)
print("Best Epoch:", checkpoint["epoch"])
print(
    "Best Validation Macro F1:",
    round(checkpoint["best_val_macro_f1"], 4)
)


# 5. Prediction
all_predictions = []
all_labels = []

with torch.no_grad():

    for input_ids, attention_mask, labels in val_loader:

        input_ids = input_ids.to(DEVICE)
        attention_mask = attention_mask.to(DEVICE)

        logits = model(
            input_ids,
            attention_mask
        )

        predictions = torch.argmax(
            logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )


# 6. Classification Report
report = classification_report(
    all_labels,
    all_predictions,
    labels=[0, 1, 2, 3],
    target_names=label_names,
    output_dict=True,
    zero_division=0
)

print("\n" + "=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3],
        target_names=label_names,
        digits=4,
        zero_division=0
    )
)


# 7. Confusion Matrix
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=[0, 1, 2, 3]
)

print("\nCONFUSION MATRIX")
print(cm)


# 8. Save results
os.makedirs(
    "results/evaluation",
    exist_ok=True
)

pd.DataFrame(report).transpose().to_csv(
    "results/evaluation/textcnn_classification_report.csv"
)

with open(
    "results/evaluation/textcnn_classification_report.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        report,
        file,
        ensure_ascii=False,
        indent=4
    )

cm_df = pd.DataFrame(
    cm,
    index=label_names,
    columns=label_names
)

cm_df.to_csv(
    "results/evaluation/textcnn_confusion_matrix.csv"
)


# 9. Plot Confusion Matrix
fig, ax = plt.subplots(figsize=(7, 6))

image = ax.imshow(cm, interpolation="nearest")

ax.set_title("TextCNN Confusion Matrix - Validation")
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")

ax.set_xticks(range(len(label_names)))
ax.set_yticks(range(len(label_names)))

ax.set_xticklabels(label_names)
ax.set_yticklabels(label_names)

for i in range(len(label_names)):
    for j in range(len(label_names)):
        ax.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )

fig.colorbar(image, ax=ax)
fig.tight_layout()

fig.savefig(
    "results/evaluation/textcnn_confusion_matrix.png",
    dpi=300
)

plt.close(fig)


# 10. Save prediction details
prediction_df = pd.DataFrame({
    "text": val_data["texts"],
    "true_label": [
        label_names[i] for i in all_labels
    ],
    "predicted_label": [
        label_names[i] for i in all_predictions
    ],
    "correct": [
        true == pred
        for true, pred in zip(
            all_labels,
            all_predictions
        )
    ]
})

prediction_df.to_csv(
    "results/evaluation/textcnn_validation_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)


# 11. Final summary
print("\n" + "=" * 60)
print("TEXTCNN EVALUATION COMPLETED")
print("=" * 60)

print("Validation samples:", len(val_data))
print("Checkpoint Epoch:", checkpoint["epoch"])

print("\nSaved:")
print("Classification Report CSV")
print("Classification Report JSON")
print("Confusion Matrix CSV")
print("Confusion Matrix PNG")
print("Validation Predictions CSV")

print("\nTEST SET WAS NOT USED.")
print("=" * 60)
