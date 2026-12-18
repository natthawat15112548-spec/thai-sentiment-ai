from pathlib import Path

import pandas as pd


INPUT_PATH = Path("results/evaluation/bilstm_validation_predictions.csv")
OUTPUT_DIR = Path("results/error_analysis")
LABEL_ORDER = ["pos", "neu", "neg", "q"]


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"ไม่พบไฟล์ {INPUT_PATH} กรุณารันจากโฟลเดอร์หลักของโปรเจกต์"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)

    required_columns = {"text", "true_label", "predicted_label", "correct"}
    missing = required_columns - set(df.columns)
    if missing:
        raise ValueError(f"ไฟล์ขาดคอลัมน์ที่จำเป็น: {sorted(missing)}")

    df["correct"] = (
        df["correct"].astype(str).str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        )
    )

    if df["correct"].isna().any():
        raise ValueError("พบค่า correct ที่ไม่ใช่ True/False หรือ 1/0")

    # Cross-check the provided correctness flag against the labels.
    calculated_correct = df["true_label"] == df["predicted_label"]
    mismatch = int((df["correct"] != calculated_correct).sum())
    if mismatch:
        raise ValueError(
            f"คอลัมน์ correct ไม่ตรงกับ true_label/predicted_label จำนวน {mismatch} แถว"
        )

    total = len(df)
    correct_count = int(df["correct"].sum())
    error_count = total - correct_count
    accuracy = correct_count / total if total else 0.0

    print("=" * 65)
    print("BiLSTM ERROR ANALYSIS - VALIDATION SET")
    print("=" * 65)
    print(f"Input: {INPUT_PATH}")
    print(f"Total samples: {total:,}")
    print(f"Correct: {correct_count:,}")
    print(f"Incorrect: {error_count:,}")
    print(f"Accuracy from prediction file: {accuracy:.4f}")
    print("Test set: NOT USED")

    # 1. Per-class performance and error counts.
    per_class_rows = []
    for label in LABEL_ORDER:
        subset = df[df["true_label"] == label]
        support = len(subset)
        class_correct = int(subset["correct"].sum())
        class_errors = support - class_correct
        per_class_rows.append({
            "true_label": label,
            "support": support,
            "correct": class_correct,
            "errors": class_errors,
            "recall": class_correct / support if support else 0.0,
            "error_rate": class_errors / support if support else 0.0,
        })

    per_class = pd.DataFrame(per_class_rows)
    per_class.to_csv(
        OUTPUT_DIR / "bilstm_error_by_true_class.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 2. Confusion counts, including correct predictions on the diagonal.
    confusion = pd.crosstab(
        df["true_label"],
        df["predicted_label"],
        dropna=False,
    ).reindex(index=LABEL_ORDER, columns=LABEL_ORDER, fill_value=0)
    confusion.to_csv(
        OUTPUT_DIR / "bilstm_error_confusion_counts.csv",
        encoding="utf-8-sig",
    )

    # 3. Most common misclassification directions.
    errors = df.loc[~df["correct"]].copy()
    if errors.empty:
        error_pairs = pd.DataFrame(
            columns=["true_label", "predicted_label", "count"]
        )
    else:
        error_pairs = (
            errors.groupby(["true_label", "predicted_label"])
            .size()
            .reset_index(name="count")
            .sort_values("count", ascending=False)
        )
    error_pairs.to_csv(
        OUTPUT_DIR / "bilstm_error_pairs.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 4. All misclassified examples, preserving the original text.
    errors.to_csv(
        OUTPUT_DIR / "bilstm_misclassified_examples.csv",
        index=False,
        encoding="utf-8-sig",
    )

    # 5. A manageable sample: up to 20 errors for each true class.
    samples = (
        errors.groupby("true_label", group_keys=False)
        .head(20)
        .reset_index(drop=True)
    )
    samples.to_csv(
        OUTPUT_DIR / "bilstm_error_samples_top20_per_class.csv",
        index=False,
        encoding="utf-8-sig",
    )

    print("\nPER-CLASS ERROR SUMMARY")
    print(per_class.to_string(index=False))

    print("\nMOST COMMON ERROR DIRECTIONS")
    if error_pairs.empty:
        print("No misclassified examples.")
    else:
        print(error_pairs.head(10).to_string(index=False))

    print("\nSaved files:")
    for path in sorted(OUTPUT_DIR.glob("*.csv")):
        print(f"- {path}")

    print("\nError analysis completed. No model was retrained.")


if __name__ == "__main__":
    main()
