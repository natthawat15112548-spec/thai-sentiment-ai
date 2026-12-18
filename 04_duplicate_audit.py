
from datasets import load_dataset
import pandas as pd
import os

print("=" * 60)
print("THAI SENTIMENT.AI - WITHIN SPLIT DUPLICATE AUDIT")
print("=" * 60)

# Load dataset
dataset = load_dataset("pythainlp/wisesight_sentiment")

label_names = dataset["train"].features["category"].names

output_dir = "results/eda"
os.makedirs(output_dir, exist_ok=True)

# Audit each split
for split_name, split_data in dataset.items():

    print(f"\n[{split_name.upper()}]")

    df = split_data.to_pandas()

    # Find duplicated texts
    duplicated = df[
        df.duplicated(subset=["texts"], keep=False)
    ].copy()

    if duplicated.empty:
        print("No duplicate texts found.")
        continue

    # Group duplicated texts
    grouped = (
        duplicated.groupby("texts")
        .agg(
            occurrences=("category", "size"),
            unique_labels=("category", "nunique"),
            labels=("category", lambda x: sorted(set(x)))
        )
        .reset_index()
    )

    grouped["label_consistent"] = (
        grouped["unique_labels"] == 1
    )

    print("Duplicate groups:", len(grouped))
    print("Duplicate rows:", len(duplicated))
    print(
        "Consistent groups:",
        int(grouped["label_consistent"].sum())
    )
    print(
        "Inconsistent groups:",
        int((~grouped["label_consistent"]).sum())
    )

    # Display examples
    for _, row in grouped.iterrows():

        labels = [
            label_names[i] for i in row["labels"]
        ]

        print("\nText:", row["texts"][:120])
        print("Occurrences:", row["occurrences"])
        print("Labels:", labels)
        print("Consistent:", row["label_consistent"])

    # Save CSV
    grouped.to_csv(
        f"{output_dir}/{split_name}_duplicate_audit.csv",
        index=False,
        encoding="utf-8-sig"
    )

print("\n" + "=" * 60)
print("WITHIN-SPLIT AUDIT COMPLETED")
print("=" * 60)
