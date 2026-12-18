from pathlib import Path

import pandas as pd


INPUT_PATH = Path("results/error_analysis/bilstm_misclassified_examples.csv")
OUTPUT_DIR = Path("results/error_analysis")
SAMPLE_PER_PAIR = 10
RANDOM_STATE = 42


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"ไม่พบไฟล์ {INPUT_PATH} กรุณารันจากโฟลเดอร์หลักของโปรเจกต์"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    errors = pd.read_csv(INPUT_PATH)

    required = {"text", "true_label", "predicted_label"}
    missing = required - set(errors.columns)
    if missing:
        raise ValueError(f"ไฟล์ขาดคอลัมน์: {sorted(missing)}")

    errors = errors.copy()
    errors.insert(0, "error_id", range(1, len(errors) + 1))

    # Count all error directions.
    pair_counts = (
        errors.groupby(["true_label", "predicted_label"])
        .size()
        .reset_index(name="total_errors")
        .sort_values("total_errors", ascending=False)
    )

    # Draw up to SAMPLE_PER_PAIR examples from each error direction.
    sampled_groups = []
    for (true_label, predicted_label), group in errors.groupby(
        ["true_label", "predicted_label"], sort=False
    ):
        sampled = group.sample(
            n=min(SAMPLE_PER_PAIR, len(group)),
            random_state=RANDOM_STATE,
        ).copy()
        sampled_groups.append(sampled)

    if sampled_groups:
        review = pd.concat(sampled_groups, ignore_index=True)
    else:
        review = errors.head(0).copy()

    review = review.merge(
        pair_counts,
        on=["true_label", "predicted_label"],
        how="left",
    )

    # Human-review columns are intentionally blank. Do not auto-assign causes.
    review["reviewed_label"] = ""
    review["error_type"] = ""
    review["review_note"] = ""

    review = review.sort_values(
        ["true_label", "predicted_label", "error_id"]
    )

    pair_path = OUTPUT_DIR / "bilstm_error_pair_counts.csv"
    review_path = OUTPUT_DIR / "bilstm_error_review_sample.csv"

    pair_counts.to_csv(pair_path, index=False, encoding="utf-8-sig")
    review.to_csv(review_path, index=False, encoding="utf-8-sig")

    print("=" * 65)
    print("BiLSTM ERROR REVIEW SAMPLE")
    print("=" * 65)
    print(f"Total misclassified examples: {len(errors):,}")
    print(f"Error directions: {len(pair_counts):,}")
    print(f"Sampling: up to {SAMPLE_PER_PAIR} examples per direction")
    print(f"Review sample rows: {len(review):,}")
    print("\nERROR DIRECTIONS")
    print(pair_counts.to_string(index=False))
    print("\nSaved:")
    print(f"- {pair_path}")
    print(f"- {review_path}")
    print("\nThe review columns are blank intentionally.")
    print("No labels were changed and no model was retrained.")


if __name__ == "__main__":
    main()
