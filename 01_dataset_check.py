
from datasets import load_dataset

print("=" * 60)
print("THAI SENTIMENT.AI - DATASET INSPECTION")
print("=" * 60)

# 1. Download Dataset
print("\n[1] Loading Wisesight Dataset...")

dataset = load_dataset(
    "pythainlp/wisesight_sentiment"
)

# 2. Display Dataset Structure
print("\n[2] Dataset Structure")
print(dataset)

# 3. Inspect Each Split
print("\n[3] Split Information")

for split_name, split_data in dataset.items():

    print(f"\n--- {split_name.upper()} ---")

    print("Number of samples:", len(split_data))
    print("Column names:", split_data.column_names)
    print("Features:", split_data.features)

    # 4. Show Sample Data
    print("\nSample records:")

    for i in range(min(3, len(split_data))):
        print(split_data[i])

print("\n" + "=" * 60)
print("DATASET INSPECTION COMPLETED")
print("=" * 60)

from collections import Counter

print("\n" + "=" * 60)
print("DATASET STATISTICS")
print("=" * 60)

label_names = dataset["train"].features["category"].names

total_samples = 0

for split_name, split_data in dataset.items():

    texts = split_data["texts"]
    labels = split_data["category"]

    total = len(split_data)
    total_samples += total

    print(f"\n[{split_name.upper()}]")
    print("Total samples:", total)

    # Label Distribution
    counts = Counter(labels)

    print("\nClass Distribution:")

    for label_id, label_name in enumerate(label_names):
        print(
            f"{label_name}: "
            f"{counts.get(label_id, 0)}"
        )

    # Missing Values
    missing_text = sum(
        text is None for text in texts
    )

    missing_label = sum(
        label is None for label in labels
    )

    # Duplicate Texts
    valid_texts = [
        text for text in texts
        if text is not None
    ]

    duplicate_count = (
        len(valid_texts) - len(set(valid_texts))
    )

    print("\nMissing Text:", missing_text)
    print("Missing Label:", missing_label)
    print("Duplicate Texts:", duplicate_count)

print("\n" + "=" * 60)
print("TOTAL SAMPLES:", total_samples)
print("=" * 60)
