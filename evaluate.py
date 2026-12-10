"""Score the trained model and the regex baseline on the held-out test set.

Usage: python evaluate.py --data data --model model
"""
import argparse, json, os
from transformers import AutoTokenizer, AutoModelForTokenClassification
from pii_common import score, format_report, predict_words, regex_predict, spans_from_bio

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data")
ap.add_argument("--model", default="model")
ap.add_argument("--show_errors", type=int, default=10, help="how many mistakes to print")
a = ap.parse_args()

docs = [json.loads(l) for l in open(os.path.join(a.data, "test.jsonl"), encoding="utf-8")]
gold = [d["labels"] for d in docs]

print("== regex baseline on test set ==")
print(format_report(score(gold, [regex_predict(d["tokens"]) for d in docs])))

tok = AutoTokenizer.from_pretrained(a.model)
model = AutoModelForTokenClassification.from_pretrained(a.model)
preds = [predict_words(model, tok, d["tokens"])[0] for d in docs]
print("\n== trained model on test set ==")
print(format_report(score(gold, preds)))

print(f"\n== first {a.show_errors} mistakes ==")
shown = 0
for d, g, p in zip(docs, gold, preds):
    gs, ps = spans_from_bio(g), spans_from_bio(p)
    for kind, spans in (("MISSED", gs - ps), ("FALSE ALARM", ps - gs)):
        for typ, s, e in sorted(spans, key=lambda x: x[1]):
            if shown >= a.show_errors: break
            ctx = " ".join(d["tokens"][max(0, s - 4):s]) + " [[" + " ".join(d["tokens"][s:e]) + "]] " + " ".join(d["tokens"][e:e + 4])
            print(f"{kind:<12}{typ:<16}{ctx}")
            shown += 1
