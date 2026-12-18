
import os
import json
from collections import Counter
from datasets import load_from_disk
from pythainlp.tokenize import word_tokenize

# Configuration
MIN_FREQ = 2
MAX_LEN = 150

# Load cleaned dataset
dataset = load_from_disk(
    "data/processed/wisesight_cleaned"
)

train_data = dataset["train"]

# Build token frequency from TRAIN only
counter = Counter()

print("Building vocabulary from TRAIN...")

for text in train_data["texts"]:
    tokens = word_tokenize(
        text,
        engine="newmm",
        keep_whitespace=False
    )
    counter.update(tokens)

# Special tokens
vocab = {
    "<PAD>": 0,
    "<UNK>": 1
}

# Deterministic ordering:
# frequency descending, then token alphabetically
valid_tokens = [
    (token, count)
    for token, count in counter.items()
    if count >= MIN_FREQ
]

valid_tokens.sort(
    key=lambda item: (-item[1], item[0])
)

for token, count in valid_tokens:
    vocab[token] = len(vocab)

# Label mapping from dataset
label_names = train_data.features["category"].names

label_mapping = {
    label: index
    for index, label in enumerate(label_names)
}

# Save artifacts
os.makedirs("artifacts", exist_ok=True)

with open(
    "artifacts/vocab.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        vocab,
        file,
        ensure_ascii=False,
        indent=2
    )

config = {
    "tokenizer": "pythainlp.newmm",
    "min_freq": MIN_FREQ,
    "max_len": MAX_LEN,
    "padding_token": "<PAD>",
    "padding_index": 0,
    "unknown_token": "<UNK>",
    "unknown_index": 1,
    "vocab_size": len(vocab),
    "label_mapping": label_mapping
}

with open(
    "artifacts/preprocessing_config.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        config,
        file,
        ensure_ascii=False,
        indent=4
    )

# Verification
print("\n" + "=" * 60)
print("VOCABULARY BUILD SUMMARY")
print("=" * 60)

print("Total unique tokens in TRAIN:", len(counter))
print("MIN_FREQ:", MIN_FREQ)
print("Vocabulary size including special tokens:", len(vocab))
print("PAD index:", vocab["<PAD>"])
print("UNK index:", vocab["<UNK>"])
print("MAX_LEN:", MAX_LEN)

print("\nLabel Mapping:")
for label, index in label_mapping.items():
    print(f"{label}: {index}")

print("\nTop 10 vocabulary tokens:")
for token, index in list(vocab.items())[2:12]:
    print(f"{token}: {index}")

assert vocab["<PAD>"] == 0
assert vocab["<UNK>"] == 1
assert len(vocab) == len(set(vocab.keys()))

print("\nSaved: artifacts/vocab.json")
print("Saved: artifacts/preprocessing_config.json")
print("\nVOCABULARY BUILD COMPLETED")
print("=" * 60)
