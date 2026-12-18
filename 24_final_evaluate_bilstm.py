import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from datasets import load_from_disk
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, TensorDataset

from src.models.bilstm import BiLSTM


# ------------------------------------------------------------
# Final Evaluation: selected BiLSTM model on TEST set only
# Do not use these results to tune or select model parameters.
# ------------------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 64

DATASET_PATH = Path("data/processed/wisesight_encoded")
PREPROCESSING_CONFIG_PATH = Path("artifacts/preprocessing_config.json")
CHECKPOINT_PATH = Path("artifacts/checkpoints/bilstm_best.pt")
OUTPUT_DIR = Path("results/final_evaluation")


def main():
    print("=" * 65)
    print("THAI SENTIMENT.AI - FINAL EVALUATION")
    print("Selected model: BiLSTM")
    print("Evaluation split: TEST ONLY")
    print("=" * 65)

    # 1. Check required files.
    for path in (DATASET_PATH, PREPROCESSING_CONFIG_PATH, CHECKPOINT_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required path not found: {path}")

    # 2. Load preprocessing configuration and checkpoint.
    with PREPROCESSING_CONFIG_PATH.open("r", encoding="utf-8") as file:
        preprocessing_config = json.load(file)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model_config = checkpoint["config"]

    # Verify critical vocabulary/sequence settings agree.
    checks = {
        "vocab_size": (
            preprocessing_config["vocab_size"],
            model_config["vocab_size"]
        ),
        "max_len": (
            preprocessing_config["max_len"],
            model_config["max_len"]
        ),
    }

    for key, (preprocess_value, checkpoint_value) in checks.items():
        if preprocess_value != checkpoint_value:
            raise ValueError(
                f"Configuration mismatch for {key}: "
                f"preprocessing={preprocess_value}, checkpoint={checkpoint_value}"
            )

    label_mapping = preprocessing_config["label_mapping"]
    label_names = [
        label for label, index in sorted(
            label_mapping.items(), key=lambda item: item[1]
        )
    ]
    label_ids = list(range(len(label_names)))

    # 3. Load TEST split only. Validation is not loaded or evaluated here.
    dataset = load_from_disk(str(DATASET_PATH))
    if "test" not in dataset:
        raise KeyError("Encoded dataset does not contain a 'test' split.")

    test_data = dataset["test"]

    X_test = torch.tensor(test_data["input_ids"], dtype=torch.long)
    M_test = torch.tensor(test_data["attention_mask"], dtype=torch.long)
    y_test = torch.tensor(test_data["labels"], dtype=torch.long)

    test_dataset = TensorDataset(X_test, M_test, y_test)
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    # 4. Rebuild the exact BiLSTM architecture from checkpoint config.
    model = BiLSTM(
        vocab_size=model_config["vocab_size"],
        embedding_dim=model_config["embedding_dim"],
        hidden_dim=model_config["hidden_dim"],
        num_layers=model_config["num_layers"],
        num_classes=len(label_names),
        dropout=model_config["dropout"],
        padding_idx=preprocessing_config["padding_index"]
    ).to(DEVICE)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("Device:", DEVICE)
    print("Checkpoint:", CHECKPOINT_PATH)
    print("Checkpoint epoch:", checkpoint["epoch"])
    print(
        "Best validation Macro F1:",
        f'{checkpoint["best_val_macro_f1"]:.4f}'
    )
    print("Test samples:", len(test_data))
    print("Test set is used only for this final evaluation.")

    # 5. Predict once on the test split.
    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for input_ids, attention_mask, labels in test_loader:
            input_ids = input_ids.to(DEVICE)
            attention_mask = attention_mask.to(DEVICE)

            logits = model(input_ids, attention_mask)
            predictions = torch.argmax(logits, dim=1)

            all_predictions.extend(predictions.cpu().tolist())
            all_labels.extend(labels.tolist())

    # 6. Classification report and confusion matrix.
    report_text = classification_report(
        all_labels,
        all_predictions,
        labels=label_ids,
        target_names=label_names,
        digits=4,
        zero_division=0
    )
    report = classification_report(
        all_labels,
        all_predictions,
        labels=label_ids,
        target_names=label_names,
        output_dict=True,
        zero_division=0
    )
    cm = confusion_matrix(
        all_labels,
        all_predictions,
        labels=label_ids
    )

    print("\n" + "=" * 65)
    print("TEST CLASSIFICATION REPORT")
    print("=" * 65)
    print(report_text)

    print("TEST CONFUSION MATRIX")
    print(cm)

    # 7. Save final evaluation artifacts in a separate directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_csv_path = OUTPUT_DIR / "bilstm_test_classification_report.csv"
    report_json_path = OUTPUT_DIR / "bilstm_test_classification_report.json"
    cm_csv_path = OUTPUT_DIR / "bilstm_test_confusion_matrix.csv"
    cm_png_path = OUTPUT_DIR / "bilstm_test_confusion_matrix.png"
    predictions_path = OUTPUT_DIR / "bilstm_test_predictions.csv"
    summary_path = OUTPUT_DIR / "bilstm_test_summary.json"

    pd.DataFrame(report).transpose().to_csv(
        report_csv_path, encoding="utf-8-sig"
    )

    with report_json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=4)

    cm_df = pd.DataFrame(
        cm, index=label_names, columns=label_names
    )
    cm_df.index.name = "true_label"
    cm_df.to_csv(cm_csv_path, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(cm, interpolation="nearest")
    ax.set_title("BiLSTM Confusion Matrix - Test")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names)
    ax.set_yticklabels(label_names)

    for i in range(len(label_names)):
        for j in range(len(label_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(cm_png_path, dpi=300)
    plt.close(fig)

    prediction_df = pd.DataFrame({
        "text": test_data["texts"],
        "true_label": [label_names[i] for i in all_labels],
        "predicted_label": [label_names[i] for i in all_predictions],
        "correct": [
            true == pred for true, pred in zip(all_labels, all_predictions)
        ]
    })
    prediction_df.to_csv(
        predictions_path, index=False, encoding="utf-8-sig"
    )

    summary = {
        "model": "BiLSTM",
        "evaluation_split": "test",
        "test_samples": len(test_data),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "best_validation_macro_f1": float(checkpoint["best_val_macro_f1"]),
        "test_accuracy": float(report["accuracy"]),
        "test_macro_f1": float(report["macro avg"]["f1-score"]),
        "test_weighted_f1": float(report["weighted avg"]["f1-score"]),
        "batch_size": BATCH_SIZE,
        "device": str(DEVICE),
        "test_used_for_model_selection_or_tuning": False
    }
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=4)

    print("\n" + "=" * 65)
    print("FINAL EVALUATION COMPLETED")
    print("=" * 65)
    print("Test samples:", len(test_data))
    print("Accuracy:", f'{summary["test_accuracy"]:.4f}')
    print("Macro F1:", f'{summary["test_macro_f1"]:.4f}')
    print("Weighted F1:", f'{summary["test_weighted_f1"]:.4f}')
    print("\nSaved files:")
    for path in (
        report_csv_path,
        report_json_path,
        cm_csv_path,
        cm_png_path,
        predictions_path,
        summary_path
    ):
        print("-", path)

    print("\nIMPORTANT: Do not use test results to tune or retrain the model.")
    print("=" * 65)


if __name__ == "__main__":
    main()
