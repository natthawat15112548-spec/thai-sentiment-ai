
import os
from collections import Counter
from itertools import combinations

import pandas as pd
from datasets import load_dataset
from pythainlp.tokenize import word_tokenize

print("=" * 60)
print("THAI SENTIMENT.AI - EDA DETAILS")
print("=" * 60)

# 1. Load Dataset
dataset = load_dataset("pythainlp/wisesight_sentiment")

output_dir = "results/eda"
os.makedirs(output_dir, exist_ok=True)

label_names = dataset["train"].features["category"].names

# ==========================================
# 2. CROSS-SPLIT DUPLICATE CHECK
# ==========================================

# ==========================================
# 2. CROSS-SPLIT DUPLICATE LABEL AUDIT
# ==========================================

print("\n[2] Duplicate Label Consistency Audit")

split_frames = {
    name: data.to_pandas()
    for name, data in dataset.items()
}

audit_results = []

for split_a, split_b in combinations(split_frames, 2):

    df_a = split_frames[split_a]
    df_b = split_frames[split_b]

    # Map each text to its unique labels
    map_a = (
        df_a.groupby("texts")["category"]
        .agg(lambda x: sorted(set(x)))
        .to_dict()
    )

    map_b = (
        df_b.groupby("texts")["category"]
        .agg(lambda x: sorted(set(x)))
        .to_dict()
    )

    common_texts = set(map_a) & set(map_b)

    print(f"\n{split_a} vs {split_b}")

    for text in sorted(common_texts):

        labels_a = [
            label_names[i] for i in map_a[text]
        ]

        labels_b = [
            label_names[i] for i in map_b[text]
        ]

        consistent = set(labels_a) == set(labels_b)

        result = {
            "split_a": split_a,
            "split_b": split_b,
            "text": text,
            "labels_a": ", ".join(labels_a),
            "labels_b": ", ".join(labels_b),
            "label_consistent": consistent
        }

        audit_results.append(result)

        print("\nText:", text)
        print(f"{split_a} Label:", labels_a)
        print(f"{split_b} Label:", labels_b)
        print("Consistent:", consistent)

audit_df = pd.DataFrame(audit_results)

audit_df.to_csv(
    f"{output_dir}/duplicate_label_audit.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nAudit Summary:")
if not audit_df.empty:
    print(
        audit_df["label_consistent"]
        .value_counts()
    )
else:
    print("No cross-split duplicates found.")

print("\n[1] Cross-Split Duplicate Analysis")

split_texts = {
    name: set(data["texts"])
    for name, data in dataset.items()
}

duplicate_results = []

for split_a, split_b in combinations(split_texts, 2):

    overlap = split_texts[split_a] & split_texts[split_b]

    print(f"\n{split_a} vs {split_b}")
    print("Duplicate unique texts:", len(overlap))

    duplicate_results.append({
        "split_a": split_a,
        "split_b": split_b,
        "duplicate_texts": len(overlap)
    })

    for text in list(overlap)[:3]:
        print("Example:", text[:150])

pd.DataFrame(duplicate_results).to_csv(
    f"{output_dir}/cross_split_duplicates.csv",
    index=False,
    encoding="utf-8-sig"
)

# ==========================================
# 3. WORD FREQUENCY BY CLASS
# ==========================================

print("\n[2] Word Frequency Analysis")

train_df = dataset["train"].to_pandas()

all_results = []

for label_id, label_name in enumerate(label_names):

    print(f"\n--- {label_name.upper()} ---")

    texts = train_df.loc[
        train_df["category"] == label_id,
        "texts"
    ]

    word_counter = Counter()

    for text in texts:

        tokens = word_tokenize(
            text,
            engine="newmm",
            keep_whitespace=False
        )

        # Keep non-empty tokens
        tokens = [
            token.strip()
            for token in tokens
            if token.strip()
        ]

        word_counter.update(tokens)

    top_words = word_counter.most_common(20)

    for word, count in top_words:
        print(f"{word}: {count}")

        all_results.append({
            "class": label_name,
            "word": word,
            "frequency": count
        })

# Save results
pd.DataFrame(all_results).to_csv(
    f"{output_dir}/word_frequency.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\n" + "=" * 60)
print("EDA DETAILS COMPLETED")
print("Results saved in:", output_dir)
print("=" * 60)
