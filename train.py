"""Fine-tune a transformer for PII token classification.

Usage: python train.py --data data --out model --epochs 2
Works on CPU (slow) or GPU (fast, picked automatically).
"""
import argparse, json, os, time
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForTokenClassification, get_linear_schedule_with_warmup
from pii_common import LABELS, LABEL2ID, ID2LABEL, score, format_report, predict_words

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--out", default="model")
ap.add_argument("--base", default="distilbert-base-cased")
ap.add_argument("--epochs", type=int, default=2)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--max_length", type=int, default=256)
ap.add_argument("--stride", type=int, default=64)
ap.add_argument("--limit", type=int, default=0, help="use only N train docs (smoke test)")
a = ap.parse_args()

def load(split):
    return [json.loads(l) for l in open(os.path.join(a.data, f"{split}.jsonl"), encoding="utf-8")]

tok = AutoTokenizer.from_pretrained(a.base)
train_docs, val_docs = load("train"), load("val")
if a.limit: train_docs, val_docs = train_docs[:a.limit], val_docs[:max(20, a.limit // 8)]

def encode(docs):
    """Cut each document into overlapping windows; label the first sub-token of every word."""
    feats = []
    for d in docs:
        enc = tok(d["tokens"], is_split_into_words=True, truncation=True, max_length=a.max_length,
                  stride=a.stride, return_overflowing_tokens=True)
        for k in range(len(enc["input_ids"])):
            labels, prev = [], None
            for w in enc.word_ids(k):
                labels.append(-100 if w is None or w == prev else LABEL2ID[d["labels"][w]])
                prev = w
            feats.append({"input_ids": enc["input_ids"][k], "attention_mask": enc["attention_mask"][k], "labels": labels})
    return feats

def collate(batch):
    m = max(len(f["input_ids"]) for f in batch)
    pad = lambda key, v: torch.tensor([f[key] + [v] * (m - len(f[key])) for f in batch])
    return {"input_ids": pad("input_ids", tok.pad_token_id), "attention_mask": pad("attention_mask", 0), "labels": pad("labels", -100)}

feats = encode(train_docs)
print(f"{len(train_docs)} train docs -> {len(feats)} windows", flush=True)
loader = DataLoader(feats, batch_size=a.batch, shuffle=True, collate_fn=collate)
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = AutoModelForTokenClassification.from_pretrained(a.base, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
total = len(loader) * a.epochs
sched = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)

best, step, t0 = -1, 0, time.time()
for ep in range(a.epochs):
    model.train()
    for batch in loader:
        loss = model(**{k: v.to(dev) for k, v in batch.items()}).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step(); opt.zero_grad()
        step += 1
        if step % 20 == 0:
            el = time.time() - t0
            print(f"epoch {ep+1} step {step}/{total} loss {loss.item():.4f} elapsed {el/60:.1f}m eta {el/step*(total-step)/60:.1f}m", flush=True)
    model.to("cpu") if dev == "cpu" else None
    preds = [predict_words(model.to("cpu"), tok, d["tokens"], a.max_length, a.stride)[0] for d in val_docs]
    model.to(dev)
    rep = score([d["labels"] for d in val_docs], preds)
    print(f"\n== validation after epoch {ep+1} ==\n{format_report(rep)}\n", flush=True)
    if rep["token_f5"] > best:
        best = rep["token_f5"]
        model.save_pretrained(a.out); tok.save_pretrained(a.out)
        print(f"saved best model to {a.out}", flush=True)
