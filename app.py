import json
from pathlib import Path

import streamlit as st
import torch
import torch.nn.functional as F
from pythainlp.tokenize import word_tokenize

from src.models.bilstm import BiLSTM


# --------------------------------------------------
# Paths and settings
# --------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = ROOT_DIR / "artifacts"
CHECKPOINT_PATH = ARTIFACT_DIR / "checkpoints" / "bilstm_best.pt"
VOCAB_PATH = ARTIFACT_DIR / "vocab.json"
CONFIG_PATH = ARTIFACT_DIR / "preprocessing_config.json"

LABEL_DISPLAY = {
    "pos": ("Positive", "ความรู้สึกเชิงบวก"),
    "neu": ("Neutral", "ความรู้สึกเป็นกลาง"),
    "neg": ("Negative", "ความรู้สึกเชิงลบ"),
    "q": ("Question", "ข้อความคำถาม"),
}


# --------------------------------------------------
# Load the exact vocabulary, preprocessing config,
# and selected BiLSTM checkpoint.
# --------------------------------------------------
@st.cache_resource
def load_artifacts():
    required_files = [CHECKPOINT_PATH, VOCAB_PATH, CONFIG_PATH]
    missing_files = [str(path.relative_to(ROOT_DIR)) for path in required_files if not path.exists()]
    if missing_files:
        raise FileNotFoundError(
            "ไม่พบไฟล์ที่จำเป็น: " + ", ".join(missing_files)
        )

    with VOCAB_PATH.open("r", encoding="utf-8") as file:
        vocab = json.load(file)

    with CONFIG_PATH.open("r", encoding="utf-8") as file:
        preprocessing_config = json.load(file)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # weights_only=False is required because the checkpoint also stores
    # training metadata/configuration. Only load this trusted project file.
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )
    model_config = checkpoint["config"]

    vocab_size = len(vocab)
    max_len = int(preprocessing_config["max_len"])

    if vocab_size != int(preprocessing_config["vocab_size"]):
        raise ValueError("ขนาด Vocabulary ไม่ตรงกับ preprocessing_config.json")

    if vocab_size != int(model_config["vocab_size"]):
        raise ValueError("ขนาด Vocabulary ไม่ตรงกับ checkpoint")

    if max_len != int(model_config["max_len"]):
        raise ValueError("MAX_LEN ไม่ตรงกับ checkpoint")

    if preprocessing_config["tokenizer"] != "pythainlp.newmm":
        raise ValueError("Tokenizer ใน config ไม่ตรงกับ pythainlp.newmm")

    model = BiLSTM(
        vocab_size=vocab_size,
        embedding_dim=int(model_config["embedding_dim"]),
        hidden_dim=int(model_config["hidden_dim"]),
        num_layers=int(model_config["num_layers"]),
        num_classes=len(preprocessing_config["label_mapping"]),
        dropout=float(model_config["dropout"]),
        padding_idx=int(preprocessing_config["padding_index"]),
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, vocab, preprocessing_config, device


# --------------------------------------------------
# Inference preprocessing: intentionally mirrors
# 11_encode_dataset.py
# --------------------------------------------------
def encode_text(text, vocab, config):
    tokens = word_tokenize(
        text,
        engine="newmm",
        keep_whitespace=False,
    )

    if not tokens:
        return None, tokens

    max_len = int(config["max_len"])
    unk_id = int(config["unknown_index"])
    pad_id = int(config["padding_index"])

    token_ids = [vocab.get(token, unk_id) for token in tokens]
    token_ids = token_ids[:max_len]

    attention_mask = [1] * len(token_ids)
    padding_length = max_len - len(token_ids)

    token_ids += [pad_id] * padding_length
    attention_mask += [0] * padding_length

    input_ids = torch.tensor([token_ids], dtype=torch.long)
    mask = torch.tensor([attention_mask], dtype=torch.long)

    return (input_ids, mask), tokens


# --------------------------------------------------
# Streamlit interface
# --------------------------------------------------
st.set_page_config(
    page_title="THAI SENTIMENT.AI",
    page_icon="💬",
    layout="centered",
)

st.title("💬 THAI SENTIMENT.AI")
st.subheader("Thai Social Media Sentiment Classification")
st.write(
    "ทดลองวิเคราะห์ข้อความภาษาไทยด้วยโมเดล Deep Learning "
    "ที่ฝึกจาก Wisesight Sentiment Corpus"
)

st.info(
    "ระบบจำแนกข้อความเป็น 4 คลาส ได้แก่ Positive, Neutral, Negative "
    "และ Question โดยใช้โมเดล BiLSTM"
)

try:
    model, vocab, config, device = load_artifacts()
except Exception as error:
    st.error(f"โหลดโมเดลหรือไฟล์ประกอบไม่สำเร็จ: {error}")
    st.stop()

st.caption(f"Model: BiLSTM | Device: {device}")

user_text = st.text_area(
    "ป้อนข้อความภาษาไทยที่ต้องการวิเคราะห์",
    height=150,
    placeholder="ตัวอย่าง: ร้านนี้บริการดีมาก ประทับใจสุด ๆ",
    max_chars=2000,
)

analyze = st.button("วิเคราะห์ความรู้สึก", type="primary", use_container_width=True)

if analyze:
    if not user_text.strip():
        st.warning("กรุณาป้อนข้อความก่อนวิเคราะห์")
    else:
        encoded, tokens = encode_text(user_text, vocab, config)

        if encoded is None:
            st.warning("ไม่พบ Token จากข้อความนี้ กรุณาลองป้อนข้อความอื่น")
        else:
            input_ids, attention_mask = encoded
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            with torch.inference_mode():
                logits = model(input_ids, attention_mask)
                probabilities = F.softmax(logits, dim=1)[0].cpu()

            label_mapping = config["label_mapping"]
            index_to_label = {
                int(index): label for label, index in label_mapping.items()
            }

            predicted_index = int(torch.argmax(probabilities).item())
            predicted_label = index_to_label[predicted_index]
            confidence = float(probabilities[predicted_index].item())

            english_name, thai_name = LABEL_DISPLAY[predicted_label]

            st.divider()
            st.markdown("### ผลการวิเคราะห์")
            st.success(f"ผลลัพธ์: **{english_name}** — {thai_name}")
            st.metric("Confidence (ความน่าจะเป็นของคลาสที่ทำนาย)", f"{confidence:.2%}")

            st.markdown("### Probability ของแต่ละคลาส")
            probability_rows = []
            for label, index in sorted(label_mapping.items(), key=lambda item: item[1]):
                english, thai = LABEL_DISPLAY[label]
                probability_rows.append(
                    {
                        "คลาส": f"{english} ({label})",
                        "ความหมาย": thai,
                        "Probability": float(probabilities[int(index)].item()),
                    }
                )

            st.dataframe(
                [
                    {
                        "คลาส": row["คลาส"],
                        "ความหมาย": row["ความหมาย"],
                        "Probability": f'{row["Probability"]:.2%}',
                    }
                    for row in probability_rows
                ],
                use_container_width=True,
                hide_index=True,
            )

            chart_data = {
                row["คลาส"]: row["Probability"] for row in probability_rows
            }
            st.bar_chart(chart_data, horizontal=True)

            with st.expander("ดูรายละเอียดการตัดคำ"):
                st.write(tokens)
                st.caption(
                    f"จำนวน Token ก่อนตัดความยาว: {len(tokens)} | "
                    f"MAX_LEN: {config['max_len']} | "
                    f"Vocabulary size: {len(vocab)}"
                )

            st.caption(
                "หมายเหตุ: Probability เป็นค่าที่โมเดลคำนวณได้ "
                "ไม่ใช่การรับประกันความถูกต้องของผลวิเคราะห์"
            )

st.divider()
st.caption(
    "THAI SENTIMENT.AI | Research Demo | "
    "Dataset: Wisesight Sentiment Corpus | Model: BiLSTM"
)
