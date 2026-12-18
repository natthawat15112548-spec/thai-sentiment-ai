import json
import torch

from datasets import load_from_disk
from src.models.baseline import BaselineModel
# Load configuration
with open(
    "artifacts/preprocessing_config.json",
    "r",
    encoding="utf-8"
) as file:
    config = json.load(file)

# Load encoded dataset
dataset = load_from_disk(
    "data/processed/wisesight_encoded"
)

# Select device
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Initialize model
model = BaselineModel(
    vocab_size=config["vocab_size"],
    embedding_dim=128,
    num_classes=4,
    dropout=0.3,
    padding_idx=0
).to(device)

# Test with actual samples
sample = dataset["train"][:4]

input_ids = torch.tensor(
    sample["input_ids"],
    dtype=torch.long
).to(device)

attention_mask = torch.tensor(
    sample["attention_mask"],
    dtype=torch.long
).to(device)

with torch.no_grad():
    logits = model(input_ids, attention_mask)

print("=" * 60)
print("BASELINE MODEL TEST")
print("=" * 60)

print("Device:", device)
print("Input shape:", input_ids.shape)
print("Output shape:", logits.shape)
print("Output:", logits)

assert logits.shape == (4, 4)
assert torch.isfinite(logits).all()

print("\nModel forward pass: PASSED")
print("BASELINE MODEL READY")
print("=" * 60)
