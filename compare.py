"""Compare the original DistilBERT (before training) with your trained model on the test set.

Usage: python compare.py                 (all 445 test essays)
       python compare.py --limit 100     (faster: first 100 essays)

The original model has no PII layer, so it gets a new random one here, exactly as it had
at the start of training. Its predictions are therefore random guesses.
"""
import argparse, json, os
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification
from transformers.utils import logging
from pii_common import LABELS, LABEL2ID, ID2LABEL, TYPES, score, predict_words

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--trained", default="model")
ap.add_argument("--original", default="distilbert-base-cased")
ap.add_argument("--limit", type=int, default=0, help="use only the first N test essays")
a = ap.parse_args()
logging.set_verbosity_error()  # hide the MISSING/UNEXPECTED load report

docs = [json.loads(l) for l in open(os.path.join(a.data, "test.jsonl"), encoding="utf-8")]
if a.limit: docs = docs[:a.limit]
gold = [d["labels"] for d in docs]
print(f"scoring on {len(docs)} test essays (the model never saw these in training)\n")

def run(name, path, fresh_head):
    print(f"running {name} ...", flush=True)
    tok = AutoTokenizer.from_pretrained(path)
    if fresh_head:
        torch.manual_seed(0)  # same random label layer every run
        model = AutoModelForTokenClassification.from_pretrained(
            path, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID)
    else:
        model = AutoModelForTokenClassification.from_pretrained(path)
    return score(gold, [predict_words(model, tok, d["tokens"])[0] for d in docs])

orig = run("original model (untrained)", a.original, True)
trained = run("trained model", a.trained, False)

print(f"\n{'':<16}{'ORIGINAL':^30}{'TRAINED':^30}")
print(f"{'type':<16}" + f"{'precision':>10}{'recall':>10}{'f1':>10}" * 2 + f"{'support':>9}")
for k in TYPES + ["micro_avg"]:
    o, t = orig[k], trained[k]
    print(f"{k:<16}{o['precision']:>10.3f}{o['recall']:>10.3f}{o['f1']:>10.3f}"
          f"{t['precision']:>10.3f}{t['recall']:>10.3f}{t['f1']:>10.3f}{t['support']:>9}")
print(f"\ntoken-level F5:  original {orig['token_f5']:.4f}   trained {trained['token_f5']:.4f}")
print(f"overall F1:      original {orig['micro_avg']['f1']:.3f}    trained {trained['micro_avg']['f1']:.3f}")
