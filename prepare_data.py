"""Split pii_dataset.csv into train/val/test JSONL files.

The split is grouped by person name, so the same person never appears in two splits.
Usage: python prepare_data.py --csv ../pii_dataset.csv --out data
"""
import argparse, ast, json, os, random
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="../pii_dataset.csv")
ap.add_argument("--out", default="data")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()

df = pd.read_csv(a.csv)
names = sorted(df["name"].fillna(df["document"]).unique())
random.Random(a.seed).shuffle(names)
n = len(names)
group = {nm: ("train" if i < 0.8 * n else "val" if i < 0.9 * n else "test") for i, nm in enumerate(names)}
os.makedirs(a.out, exist_ok=True)
files = {s: open(os.path.join(a.out, f"{s}.jsonl"), "w", encoding="utf-8") for s in ("train", "val", "test")}
counts = dict.fromkeys(files, 0)
for _, r in df.iterrows():
    tokens, labels = ast.literal_eval(r["tokens"]), ast.literal_eval(r["labels"])
    assert len(tokens) == len(labels)
    s = group[r["name"] if isinstance(r["name"], str) else r["document"]]
    files[s].write(json.dumps({"id": r["document"], "tokens": tokens, "labels": labels}) + "\n")
    counts[s] += 1
for f in files.values(): f.close()
print("documents per split:", counts)
