"""
THAI SENTIMENT.AI
Step 29 (fixed): Export all Train Question (q) samples for manual inspection.

Run from project root:
    python 29_export_train_question_review.py

TRAIN split only. Does not modify labels, data, checkpoints, or models.
"""

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
from datasets import ClassLabel, load_from_disk
from pythainlp.tokenize import word_tokenize

DATASET_PATH = Path("data/processed/wisesight_encoded")
OUTPUT_DIR = Path("results/error_analysis/question_train_review")
EXPECTED_Q_COUNT = 457

QUESTION_MARKERS = [
    "ไหม", "มั้ย", "หรือไม่", "หรือเปล่า", "รึเปล่า", "หรือยัง",
    "เท่าไหร่", "เท่าไร", "กี่", "อะไร", "ไหน", "ใคร", "เมื่อไหร่",
    "ทำไม", "อย่างไร", "ยังไง", "หรือ", "หรอ", "เหรอ", "ป่ะ",
    "คะ", "ค่ะ", "ครับ"
]

def resolve_label_name(value, feature):
    """Resolve a stored label ID or string to its class name."""
    if isinstance(value, str):
        return value.strip().lower()
    if isinstance(feature, ClassLabel):
        return feature.int2str(int(value)).strip().lower()
    # Fallback for datasets saved with integer labels but no ClassLabel metadata.
    fallback = {0: "pos", 1: "neu", 2: "neg", 3: "q"}
    return fallback.get(int(value), str(value))

def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"ไม่พบ Dataset: {DATASET_PATH}")

    dataset = load_from_disk(str(DATASET_PATH))
    if "train" not in dataset:
        raise KeyError("ไม่พบ split 'train'")

    train = dataset["train"]
    required = {"texts", "category"}
    missing = required - set(train.column_names)
    if missing:
        raise KeyError(f"ไม่พบคอลัมน์: {sorted(missing)}")

    label_feature = train.features["category"]
    print("ชนิดข้อมูล category:", type(label_feature).__name__)
    print("Feature category:", label_feature)

    label_counts = Counter(
        resolve_label_name(value, label_feature)
        for value in train["category"]
    )
    print("จำนวนข้อมูลแต่ละ Label ใน Train:", dict(label_counts))

    rows = []
    token_counter = Counter()
    marker_counter = Counter()

    for source_index, item in enumerate(train):
        label_name = resolve_label_name(item["category"], label_feature)
        if label_name != "q":
            continue

        text = "" if item["texts"] is None else str(item["texts"])
        tokens = word_tokenize(text, engine="newmm", keep_whitespace=False)
        token_counter.update(tokens)

        marker_hits = [marker for marker in QUESTION_MARKERS if marker in text]
        marker_counter.update(marker_hits)

        rows.append({
            "review_id": len(rows) + 1,
            "source_train_index": source_index,
            "label": label_name,
            "raw_label_value": str(item["category"]),
            "text": text,
            "char_length": len(text),
            "token_length": len(tokens),
            "tokens": " | ".join(tokens),
            "has_question_mark": any(mark in text for mark in ["?", "？"]),
            "has_question_marker": bool(marker_hits),
            "question_markers_found": " | ".join(marker_hits),
            "has_negation_word": any(
                word in text for word in ["ไม่", "ไม่ได้", "ไม่มี", "อย่า", "ห้าม"]
            ),
            "has_emoji_or_symbol": bool(re.search(r"[^\w\sก-๙]", text)),
        })

    if not rows:
        raise RuntimeError(
            "ยังไม่พบ label=q หลังแปลงชื่อ Label แล้ว "
            "โปรดส่งบรรทัด Feature category และจำนวน Label ใน Train มาให้ตรวจสอบ"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)

    csv_path = OUTPUT_DIR / "train_question_all_457.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    marker_df = pd.DataFrame(
        [{"marker": marker, "count": count}
         for marker, count in marker_counter.most_common()]
    )
    marker_path = OUTPUT_DIR / "question_marker_frequency.csv"
    marker_df.to_csv(marker_path, index=False, encoding="utf-8-sig")

    token_df = pd.DataFrame(
        [{"token": token, "count": count}
         for token, count in token_counter.most_common(100)]
    )
    token_path = OUTPUT_DIR / "question_token_frequency_top100.csv"
    token_df.to_csv(token_path, index=False, encoding="utf-8-sig")

    summary = {
        "dataset_path": str(DATASET_PATH),
        "split_used": "train",
        "label_used": "q",
        "train_label_counts": dict(label_counts),
        "actual_question_samples": len(df),
        "expected_question_samples": EXPECTED_Q_COUNT,
        "count_matches_expected": len(df) == EXPECTED_Q_COUNT,
        "has_question_mark_count": int(df["has_question_mark"].sum()),
        "has_question_marker_count": int(df["has_question_marker"].sum()),
        "has_negation_word_count": int(df["has_negation_word"].sum()),
        "mean_char_length": round(float(df["char_length"].mean()), 2),
        "median_char_length": round(float(df["char_length"].median()), 2),
        "mean_token_length": round(float(df["token_length"].mean()), 2),
        "note": "Marker counts are heuristic aids for manual review only; no labels are changed."
    }

    summary_path = OUTPUT_DIR / "question_train_review_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("=" * 65)
    print("TRAIN QUESTION REVIEW EXPORT")
    print("=" * 65)
    print(f"Train ทั้งหมด             : {len(train):,}")
    print(f"ตัวอย่าง label=q ที่พบ    : {len(df):,}")
    print(f"จำนวนตรงกับที่คาด (457)   : {'YES' if len(df) == EXPECTED_Q_COUNT else 'NO'}")
    print(f"มีเครื่องหมาย ?           : {summary['has_question_mark_count']}")
    print(f"พบคำ/รูปแบบคำถาม         : {summary['has_question_marker_count']}")
    print(f"พบคำปฏิเสธ                : {summary['has_negation_word_count']}")
    print(f"ความยาวข้อความเฉลี่ย      : {summary['mean_char_length']} ตัวอักษร")
    print(f"จำนวน token เฉลี่ย         : {summary['mean_token_length']}")
    print("-" * 65)
    print("บันทึกไฟล์แล้ว:")
    print(f"1. {csv_path}")
    print(f"2. {marker_path}")
    print(f"3. {token_path}")
    print(f"4. {summary_path}")
    print("หมายเหตุ: ตัวบ่งชี้เป็นเพียงตัวช่วยตรวจสอบ ไม่ใช่การตัดสิน Label")

if __name__ == "__main__":
    main()
