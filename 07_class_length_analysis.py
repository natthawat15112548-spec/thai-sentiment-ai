
import numpy as np
import pandas as pd
from datasets import load_from_disk
from pythainlp.tokenize import word_tokenize

dataset = load_from_disk("data/processed/wisesight_cleaned")
train_data = dataset["train"]

label_names = train_data.features["category"].names
records = []

for row in train_data:
    tokens = word_tokenize(
        row["texts"],
        engine="newmm",
        keep_whitespace=False
    )

    records.append({
        "label": label_names[row["category"]],
        "token_length": len(tokens)
    })

df = pd.DataFrame(records)

print("=" * 60)
print("TOKEN LENGTH BY CLASS")
print("=" * 60)

for label in label_names:
    lengths = df.loc[
        df["label"] == label,
        "token_length"
    ].to_numpy()

    print(f"\n[{label.upper()}]")
    print("Samples:", len(lengths))
    print("Median:", np.median(lengths))
    print("95th percentile:", int(np.percentile(lengths, 95)))

    for max_len in [100, 150, 200]:
        covered = np.sum(lengths <= max_len)
        coverage = covered / len(lengths) * 100
        truncated = len(lengths) - covered

        print(
            f"MAX_LEN={max_len}: "
            f"{coverage:.2f}% covered, "
            f"{truncated} truncated"
        )

df.to_csv(
    "results/eda/class_token_lengths.csv",
    index=False
)

print("\nSaved: results/eda/class_token_lengths.csv")
print("\nCLASS LENGTH ANALYSIS COMPLETED")
print("=" * 60)
