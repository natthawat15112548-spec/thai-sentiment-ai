
from collections import Counter
from datasets import load_from_disk
from pythainlp.tokenize import word_tokenize

dataset = load_from_disk("data/processed/wisesight_cleaned")

train_data = dataset["train"]
val_data = dataset["validation"]

print("Building vocabulary from TRAIN only...")

counter = Counter()

for text in train_data["texts"]:
    tokens = word_tokenize(
        text,
        engine="newmm",
        keep_whitespace=False
    )
    counter.update(tokens)

print("\n" + "=" * 60)
print("OOV ANALYSIS ON VALIDATION")
print("=" * 60)

val_tokens = []

for text in val_data["texts"]:
    tokens = word_tokenize(
        text,
        engine="newmm",
        keep_whitespace=False
    )
    val_tokens.extend(tokens)

total_tokens = len(val_tokens)
print("Validation samples:", len(val_data))
print("Validation tokens:", total_tokens)

for min_freq in [1, 2, 3, 5, 10]:

    vocab = {
        token
        for token, count in counter.items()
        if count >= min_freq
    }

    oov_count = sum(
        1 for token in val_tokens
        if token not in vocab
    )

    oov_rate = (
        oov_count / total_tokens * 100
        if total_tokens else 0
    )

    print(f"\nMIN_FREQ={min_freq}")
    print("Vocabulary size:", len(vocab))
    print("OOV tokens:", oov_count)
    print("OOV rate:", f"{oov_rate:.2f}%")

print("\nOOV ANALYSIS COMPLETED")
print("=" * 60)
