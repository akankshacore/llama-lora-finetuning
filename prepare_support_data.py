import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Paths are relative to this file, so the repo works under any folder name.
# Pass a CSV path to use a fresh Kaggle download instead of the bundled copy.
project = Path(__file__).resolve().parent
source = Path(sys.argv[1]) if len(sys.argv) > 1 else project / "data/raw/customer-it-support.csv"
output = project / "data/support"

df = pd.read_csv(source)
df = df[df["language"].astype(str).str.strip().str.lower() == "en"].copy()

for col in ["subject", "body", "answer"]:
    df[col] = df[col].fillna("").astype(str).str.strip()

# Subject is useful but optional; body and answer are essential.
df = df[(df["body"] != "") & (df["answer"] != "")]
df = df.drop_duplicates(subset=["body", "answer"]).reset_index(drop=True)

records = []
for _, row in df.iterrows():
    question = row["subject"]
    body = row["body"]
    prompt = f"Support ticket:\n{body}"
    if question:
        prompt = f"Subject: {question}\n\n{prompt}"

    records.append({
        "messages": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": row["answer"]},
        ]
    })

# 80% train, 10% validation, 10% test
train, temporary = train_test_split(
    records, test_size=0.2, random_state=42
)
valid, test = train_test_split(
    temporary, test_size=0.5, random_state=42
)

output.mkdir(parents=True, exist_ok=True)

for name, items in [
    ("train.jsonl", train),
    ("valid.jsonl", valid),
    ("test.jsonl", test),
]:
    with (output / name).open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

print(f"English usable examples: {len(records)}")
print(f"Train: {len(train)} | Validation: {len(valid)} | Test: {len(test)}")
print(f"Files saved to: {output}")
print("First training example:")
print(json.dumps(train[0], ensure_ascii=False, indent=2))
