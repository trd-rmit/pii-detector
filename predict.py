"""Detect PII in a string you type.

Usage: python predict.py "My name is Jane Doe, email jane@x.com"
   or: python predict.py            (then type lines; empty line quits)
"""
import sys
from transformers import AutoTokenizer, AutoModelForTokenClassification
from pii_common import detect

tok = AutoTokenizer.from_pretrained("model")
model = AutoModelForTokenClassification.from_pretrained("model")

def show(text):
    ents = detect(model, tok, text)
    if not ents:
        print("  no PII found")
    for e in ents:
        print(f"  {e['type']:<16}{e['text']!r:<40} confidence {e['score']:.2f}")
    red = text
    for e in sorted(ents, key=lambda x: -x["start"]):
        red = red[:e["start"]] + f"[{e['type']}]" + red[e["end"]:]
    print("  redacted:", red)

if len(sys.argv) > 1:
    show(" ".join(sys.argv[1:]))
else:
    while True:
        text = input("\ntext> ").strip()
        if not text: break
        show(text)
