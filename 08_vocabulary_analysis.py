
from collections import Counter
from datasets import load_from_disk
from pythainlp.tokenize import word_tokenize

dataset = load_from_disk("data/processed/wisesight_cleaned")
train_data = dataset["train"]

token_counter = Counter()

print("Analyzing vocabulary from TRAIN only...")

for text in train_data["texts"]:
    tokens = word_tokenize(
        text,
        engine="newmm",
        keep_whitespace=False
    )
    token_counter.update(tokens)

print("\n" + "=" * 60)
print("VOCABULARY ANALYSIS")
print("=" * 60)

print("Total tokens:", sum(token_counter.values()))
print("Unique tokens:", len(token_counter))

print("\n[VOCAB SIZE BY MIN_FREQ]")

for min_freq in [1, 2, 3, 5, 10]:
    vocab_size = sum(
        1 for count in token_counter.values()
        if count >= min_freq
    )
    print(f"MIN_FREQ={min_freq}: {vocab_size} words")

print("\n[TOP 30 MOST FREQUENT TOKENS]")

for token, count in token_counter.most_common(30):
    print(f"{repr(token)}: {count}")

print("\n[RARE TOKEN COUNTS]")

for min_freq in [1, 2, 3, 5, 10]:
    rare_count = sum(
        count for count in token_counter.values()
        if count < min_freq
    )
    print(
        f"Tokens occurring fewer than {min_freq} times: "
        f"{rare_count}"
    )

print("\nVOCABULARY ANALYSIS COMPLETED")
print("=" * 60)
