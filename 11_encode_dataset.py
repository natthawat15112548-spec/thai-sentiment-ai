
import os
import json
from datasets import load_from_disk, DatasetDict
from pythainlp.tokenize import word_tokenize

print("=" * 60)
print("THAI SENTIMENT.AI - ENCODE DATASET")
print("=" * 60)

# Load cleaned dataset
dataset = load_from_disk(
    "data/processed/wisesight_cleaned"
)

# Load vocabulary and preprocessing config
with open(
    "artifacts/vocab.json",
    "r",
    encoding="utf-8"
) as file:
    vocab = json.load(file)

with open(
    "artifacts/preprocessing_config.json",
    "r",
    encoding="utf-8"
) as file:
    config = json.load(file)

MAX_LEN = config["max_len"]
UNK_ID = vocab["<UNK>"]
PAD_ID = vocab["<PAD>"]

print("\nVocabulary size:", len(vocab))
print("MAX_LEN:", MAX_LEN)

# Convert text to token IDs
def encode_batch(batch):
    all_input_ids = []
    all_attention_masks = []
    all_labels = []

    for text, label in zip(
        batch["texts"],
        batch["category"]
    ):
        tokens = word_tokenize(
            text,
            engine="newmm",
            keep_whitespace=False
        )

        token_ids = [
            vocab.get(token, UNK_ID)
            for token in tokens
        ]

        # Truncate
        token_ids = token_ids[:MAX_LEN]

        # Attention mask before padding
        attention_mask = [1] * len(token_ids)

        # Padding
        padding_length = MAX_LEN - len(token_ids)

        token_ids += [PAD_ID] * padding_length
        attention_mask += [0] * padding_length

        all_input_ids.append(token_ids)
        all_attention_masks.append(attention_mask)
        all_labels.append(label)

    return {
        "input_ids": all_input_ids,
        "attention_mask": all_attention_masks,
        "labels": all_labels
    }

# Encode all splits using the same vocabulary
encoded_splits = {}

for split_name, split_data in dataset.items():
    print(f"\nEncoding {split_name}...")

    encoded_splits[split_name] = split_data.map(
        encode_batch,
        batched=True,
        desc=f"Encoding {split_name}"
    )

encoded_dataset = DatasetDict(encoded_splits)

# Verify encoded data
print("\n" + "=" * 60)
print("ENCODING VERIFICATION")
print("=" * 60)

for split_name, split_data in encoded_dataset.items():
    print(f"\n[{split_name.upper()}]")
    print("Samples:", len(split_data))

    assert all(
        len(ids) == MAX_LEN
        for ids in split_data["input_ids"]
    )

    assert all(
        len(mask) == MAX_LEN
        for mask in split_data["attention_mask"]
    )

    assert all(
        label in [0, 1, 2, 3]
        for label in split_data["labels"]
    )

    print("Input shape:", (len(split_data), MAX_LEN))
    print("Sequence length check: PASSED")
    print("Label check: PASSED")

# Verify one training example
sample = encoded_dataset["train"][0]

print("\n[TRAIN SAMPLE]")
print("Original text:", sample["texts"])
print("Token IDs:", sample["input_ids"][:20])
print("Attention mask:", sample["attention_mask"][:20])
print("Label:", sample["labels"])

# Save encoded dataset
output_dir = "data/processed/wisesight_encoded"

if os.path.exists(output_dir):
    raise FileExistsError(
        f"{output_dir} already exists. "
        "Use a new output folder to avoid overwriting."
    )

encoded_dataset.save_to_disk(output_dir)

print("\nSaved:", output_dir)
print("\nDATASET ENCODING COMPLETED")
print("=" * 60)
