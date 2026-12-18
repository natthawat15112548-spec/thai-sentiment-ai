
import json
import torch

from datasets import load_from_disk
from src.models.bilstm import BiLSTM

with open(
    "artifacts/preprocessing_config.json",
    "r",
    encoding="utf-8"
) as file:
    config = json.load(file)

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

model = BiLSTM(
    vocab_size=config["vocab_size"],
    embedding_dim=128,
    hidden_dim=128,
    num_layers=1,
    num_classes=4,
    dropout=0.3,
    padding_idx=0
).to(device)

model.eval()

with torch.no_grad():
    logits = model(
        input_ids.to(device),
        attention_mask.to(device)
    )

print("=" * 60)
print("BILSTM MODEL TEST")
print("=" * 60)

print("Device:", device)
print("Input shape:", input_ids.shape)
print("Output shape:", logits.shape)
print("Output:", logits)

assert logits.shape == (4, 4)
assert torch.isfinite(logits).all()

print("\nForward pass: PASSED")
print("BILSTM MODEL READY")
print("=" * 60)
