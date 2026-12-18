
import os
import json
from datasets import load_dataset, DatasetDict

print("=" * 65)
print("THAI SENTIMENT.AI - DATA CLEANING")
print("=" * 65)

# ==========================================
# 1. LOAD ORIGINAL DATASET
# ==========================================

print("\n[1] Loading Original Dataset...")

dataset = load_dataset("pythainlp/wisesight_sentiment")

label_names = dataset["train"].features["category"].names

raw_train = dataset["train"]
raw_val = dataset["validation"]
raw_test = dataset["test"]

print("Original Train:", len(raw_train))
print("Original Validation:", len(raw_val))
print("Original Test:", len(raw_test))

# ==========================================
# 2. FIND INTERNAL LABEL CONFLICTS
# ==========================================

def find_conflicting_texts(split_data):

    text_labels = {}

    for row in split_data:
        text = row["texts"]
        label = row["category"]

        text_labels.setdefault(text, set()).add(label)

    return {
        text
        for text, labels in text_labels.items()
        if len(labels) > 1
    }


print("\n[2] Checking Internal Label Conflicts...")

train_conflicts = find_conflicting_texts(raw_train)
val_conflicts = find_conflicting_texts(raw_val)

print("Train conflicting groups:", len(train_conflicts))
print("Validation conflicting groups:", len(val_conflicts))

# ==========================================
# 3. CHECK CROSS-SPLIT OVERLAP
# ==========================================

print("\n[3] Checking Cross-Split Duplicates...")

val_texts = set(raw_val["texts"])
test_texts = set(raw_test["texts"])

# Remove from Train if text appears in original
# Validation or Test, regardless of its label.
train_cross_split_conflicts = (
    val_texts | test_texts
)

print(
    "Train texts overlapping Validation:",
    len(set(raw_train["texts"]) & val_texts)
)

print(
    "Train texts overlapping Test:",
    len(set(raw_train["texts"]) & test_texts)
)

# ==========================================
# 4. BUILD CLEANED TRAIN
# ==========================================

print("\n[4] Cleaning Train...")

train_remove_texts = (
    train_conflicts | train_cross_split_conflicts
)

clean_train_indices = [
    i for i, row in enumerate(raw_train)
    if row["texts"] not in train_remove_texts
]

clean_train = raw_train.select(clean_train_indices)

# ==========================================
# 5. BUILD CLEANED VALIDATION
# ==========================================

print("\n[5] Cleaning Validation...")

val_remove_texts = val_conflicts

clean_val_indices = [
    i for i, row in enumerate(raw_val)
    if row["texts"] not in val_remove_texts
]

clean_val = raw_val.select(clean_val_indices)

# ==========================================
# 6. PRESERVE ORIGINAL TEST
# ==========================================

print("\n[6] Preserving Original Test...")

clean_test = raw_test

# ==========================================
# 7. FINAL DATASET
# ==========================================

cleaned_dataset = DatasetDict({
    "train": clean_train,
    "validation": clean_val,
    "test": clean_test
})

# ==========================================
# 8. VERIFY NO CROSS-SPLIT DUPLICATES
# ==========================================

print("\n[7] Final Leakage Verification...")

final_texts = {
    name: set(split["texts"])
    for name, split in cleaned_dataset.items()
}

assert not (final_texts["train"] & final_texts["validation"])
assert not (final_texts["train"] & final_texts["test"])
assert not (final_texts["validation"] & final_texts["test"])

assert len(clean_test) == len(raw_test)

print("Train vs Validation: 0")
print("Train vs Test: 0")
print("Validation vs Test: 0")
print("Test preservation: PASSED")

# ==========================================
# 9. SAVE CLEANED DATASET
# ==========================================

output_dir = "data/processed/wisesight_cleaned"

os.makedirs("data/processed", exist_ok=True)

if os.path.exists(output_dir):
    raise FileExistsError(
        f"{output_dir} already exists. "
        "Use a new output folder to avoid overwriting."
    )

cleaned_dataset.save_to_disk(output_dir)

# ==========================================
# 10. SAVE CLEANING REPORT
# ==========================================

report = {
    "train": {
        "original": len(raw_train),
        "cleaned": len(clean_train),
        "removed": len(raw_train) - len(clean_train),
        "internal_conflict_groups": len(train_conflicts),
    },
    "validation": {
        "original": len(raw_val),
        "cleaned": len(clean_val),
        "removed": len(raw_val) - len(clean_val),
        "internal_conflict_groups": len(val_conflicts),
    },
    "test": {
        "original": len(raw_test),
        "cleaned": len(clean_test),
        "removed": len(raw_test) - len(clean_test),
    },
}

with open(
    "results/eda/cleaning_report.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(report, file, ensure_ascii=False, indent=4)

# ==========================================
# 11. PRINT SUMMARY
# ==========================================

print("\n" + "=" * 65)
print("CLEANING SUMMARY")
print("=" * 65)

for split_name, values in report.items():

    print(f"\n[{split_name.upper()}]")

    for key, value in values.items():
        print(f"{key}: {value}")

print("\nTotal Cleaned Samples:", sum(
    len(split) for split in cleaned_dataset.values()
))

print("\nSaved Dataset:", output_dir)
print("Saved Report: results/eda/cleaning_report.json")

print("\nDATA CLEANING COMPLETED SUCCESSFULLY")
print("=" * 65)
