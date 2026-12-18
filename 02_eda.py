
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import load_dataset

# ==========================================
# THAI SENTIMENT.AI - EXPLORATORY DATA ANALYSIS
# ==========================================

print("=" * 55)
print("THAI SENTIMENT.AI - EDA")
print("=" * 55)

# 1. Load Dataset
print("\n[1] Loading Dataset...")

dataset = load_dataset("pythainlp/wisesight_sentiment")

label_names = dataset["train"].features["category"].names

# 2. Create Output Directory
output_dir = "results/eda"
os.makedirs(output_dir, exist_ok=True)

# 3. Convert Dataset to DataFrame
dataframes = {}

for split_name, split_data in dataset.items():

    df = split_data.to_pandas()

    df["label_name"] = df["category"].map(
        lambda x: label_names[x]
    )

    df["text_length"] = df["texts"].str.len()

    dataframes[split_name] = df

    print(
        f"{split_name}: {len(df):,} samples"
    )

# ==========================================
# 4. CLASS DISTRIBUTION
# ==========================================

print("\n[2] Class Distribution")

train_df = dataframes["train"]

class_counts = (
    train_df["label_name"]
    .value_counts()
    .reindex(label_names)
)

print(class_counts)

plt.figure(figsize=(10, 6))

sns.barplot(
    x=class_counts.index,
    y=class_counts.values
)

plt.title("Wisesight Train Class Distribution")
plt.xlabel("Sentiment Class")
plt.ylabel("Number of Samples")

plt.tight_layout()

plt.savefig(
    f"{output_dir}/class_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 5. TEXT LENGTH DISTRIBUTION
# ==========================================

print("\n[3] Text Length Analysis")

print(
    train_df.groupby("label_name")["text_length"]
    .agg(["count", "mean", "median", "min", "max"])
)

plt.figure(figsize=(10, 6))

sns.histplot(
    data=train_df,
    x="text_length",
    bins=50,
    kde=True
)

plt.title("Thai Text Length Distribution")
plt.xlabel("Number of Characters")
plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    f"{output_dir}/text_length_distribution.png",
    dpi=300
)

plt.close()

# ==========================================
# 6. SAVE STATISTICS
# ==========================================

class_counts.to_csv(
    f"{output_dir}/class_counts.csv",
    encoding="utf-8-sig"
)

print("\n[4] EDA Files Saved")

print(f"Output Directory: {output_dir}")

print("\nEDA COMPLETED SUCCESSFULLY")
