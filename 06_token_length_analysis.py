
import numpy as np
import pandas as pd
from datasets import load_from_disk
from pythainlp.tokenize import word_tokenize

print("=" * 60)
print("TOKEN LENGTH ANALYSIS")
print("=" * 60)

dataset = load_from_disk("data/processed/wisesight_cleaned")
train_data = dataset["train"]

token_lengths = []

for text in train_data["texts"]:
    tokens = word_tokenize(
        text,
        engine="newmm",
        keep_whitespace=False
    )
    token_lengths.append(len(tokens))

lengths = np.array(token_lengths)

print("\n[TRAIN TOKEN LENGTH]")
print("Total samples:", len(lengths))
print("Minimum:", lengths.min())
print("Maximum:", lengths.max())
print("Mean:", round(lengths.mean(), 2))
print("Median:", np.median(lengths))

print("\n[PERCENTILES]")
for p in [50, 75, 90, 95, 97, 99]:
    print(f"{p}th percentile:", int(np.percentile(lengths, p)))

print("\n[SEQUENCE LENGTH COVERAGE]")
for max_len in [50, 100, 150, 200, 300]:
    covered = np.sum(lengths <= max_len)
    percentage = covered / len(lengths) * 100

    print(
        f"MAX_LEN={max_len}: "
        f"{covered}/{len(lengths)} "
        f"({percentage:.2f}%)"
    )

df = pd.DataFrame({
    "token_length": lengths
})

df.to_csv(
    "results/eda/train_token_lengths.csv",
    index=False
)

print("\nSaved: results/eda/train_token_lengths.csv")
print("\nTOKEN LENGTH ANALYSIS COMPLETED")
print("=" * 60)
