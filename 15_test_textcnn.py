
import json
import torch

from datasets import load_from_disk
from src.models.textcnn import TextCNN

# Load configuration
with open(
    "artifacts/preprocessing_config.json",
    "r",
    encoding="utf-8"
) as file:
    config = json.load(file)

# Load actual training samples
dataset = load_from_disk(
    "data/processed/wisesight_encoded"
)

sample = dataset["train"][:4]

input_ids = torch.tensor(
    sample["input_ids"],
    dtype=torch.long
)

attention_mask = torch.tensor(
    sample["attention_mask"],
    dtype=torch.long
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Initialize TextCNN
model = TextCNN(
    vocab_size=config["vocab_size"],
    embedding_dim=128,
    num_filters=100,
    kernel_sizes=(2, 3, 4),
    num_classes=4,
    dropout=0.3,
    padding_idx=0
).to(device)

input_ids = input_ids.to(device)
attention_mask = attention_mask.to(device)

# Forward pass
model.eval()

with torch.no_grad():
    logits = model(
        input_ids,
        attention_mask
    )

print("=" * 60)
print("TEXTCNN MODEL TEST")
print("=" * 60)

print("Device:", device)
print("Input shape:", input_ids.shape)
print("Output shape:", logits.shape)
print("Output:", logits)

assert logits.shape == (4, 4)
assert torch.isfinite(logits).all()

print("\nForward pass: PASSED")
print("TEXTCNN MODEL READY")
print("=" * 60)
