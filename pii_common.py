"""Shared helpers: labels, metrics, regex baseline, and string inference."""
import re
from collections import defaultdict

TYPES = ["NAME_STUDENT", "EMAIL", "STREET_ADDRESS", "PHONE_NUM", "USERNAME", "URL_PERSONAL"]
LABELS = ["O"] + [f"{p}-{t}" for t in TYPES for p in ("B", "I")]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}


def spans_from_bio(labels):
    """Word-level BIO labels -> set of (type, start_word, end_word_exclusive)."""
    spans, start, cur = set(), None, None
    for i, lab in enumerate(list(labels) + ["O"]):
        typ = lab[2:] if lab != "O" else None
        if cur is not None and (lab.startswith("B-") or typ != cur):
            spans.add((cur, start, i))
            cur = None
        if typ is not None and cur is None:
            cur, start = typ, i
    return spans


def prf(tp, fp, fn, beta=1.0):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    b2 = beta * beta
    f = (1 + b2) * p * r / (b2 * p + r) if p + r else 0.0
    return p, r, f


def score(gold_docs, pred_docs):
    """Entity-level exact-match P/R/F1 per type, plus token-level micro F5."""
    c = defaultdict(lambda: [0, 0, 0])
    tok = [0, 0, 0]
    for g, p in zip(gold_docs, pred_docs):
        gs, ps = spans_from_bio(g), spans_from_bio(p)
        for s in ps:
            c[s[0]][0 if s in gs else 1] += 1
        for s in gs - ps:
            c[s[0]][2] += 1
        for a, b in zip(g, p):
            if b != "O" and a == b: tok[0] += 1
            else:
                if b != "O": tok[1] += 1
                if a != "O": tok[2] += 1
    out = {}
    for t in TYPES:
        tp, fp, fn = c[t]
        p, r, f = prf(tp, fp, fn)
        out[t] = {"precision": p, "recall": r, "f1": f, "support": tp + fn}
    tp, fp, fn = (sum(c[t][i] for t in TYPES) for i in range(3))
    p, r, f = prf(tp, fp, fn)
    out["micro_avg"] = {"precision": p, "recall": r, "f1": f, "support": tp + fn}
    out["token_f5"] = prf(*tok, beta=5)[2]
    return out


def format_report(rep):
    lines = [f"{'type':<16}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>9}"]
    for k in TYPES + ["micro_avg"]:
        v = rep[k]
        lines.append(f"{k:<16}{v['precision']:>10.3f}{v['recall']:>10.3f}{v['f1']:>10.3f}{v['support']:>9}")
    lines.append(f"token-level F5 (recall-weighted): {rep['token_f5']:.4f}")
    return "\n".join(lines)


# ---------- regex baseline ----------
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
RE_URL = re.compile(r"(https?://|www\.)\S+", re.I)
RE_PHONE_TOKEN = re.compile(r"^[\(\+]?\d[\d\-\.\)x]*\d[.,;!?]?$|^\(\d+\)$")


def regex_predict(tokens):
    """Rule-based labels for one tokenised document (EMAIL, URL, PHONE only)."""
    labels = ["O"] * len(tokens)
    for i, t in enumerate(tokens):
        if RE_EMAIL.search(t): labels[i] = "B-EMAIL"
        elif RE_URL.search(t): labels[i] = "B-URL_PERSONAL"
    i = 0
    while i < len(tokens):
        j = i
        while j < len(tokens) and labels[j] == "O" and RE_PHONE_TOKEN.match(tokens[j]): j += 1
        if sum(ch.isdigit() for ch in "".join(tokens[i:j])) >= 7:
            labels[i] = "B-PHONE_NUM"
            for k in range(i + 1, j): labels[k] = "I-PHONE_NUM"
        i = max(j, i + 1)
    return labels


# ---------- model inference ----------
def predict_words(model, tokenizer, words, max_length=256, stride=64, batch_size=32):
    """Predict one label + confidence per whitespace word, using overlapping windows."""
    import torch
    enc = tokenizer(words, is_split_into_words=True, truncation=True, max_length=max_length,
                    stride=stride, return_overflowing_tokens=True, padding=True, return_tensors="pt")
    n = enc["input_ids"].shape[0]
    probs = torch.zeros(len(words), len(LABELS))
    model.eval()
    with torch.no_grad():
        for b in range(0, n, batch_size):
            out = model(input_ids=enc["input_ids"][b:b + batch_size],
                        attention_mask=enc["attention_mask"][b:b + batch_size]).logits.softmax(-1)
            for k in range(out.shape[0]):
                seen = set()
                for pos, w in enumerate(enc.word_ids(b + k)):
                    if w is not None and w not in seen:  # first sub-token of each word
                        seen.add(w)
                        probs[w] += out[k, pos]
    probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-9)
    conf, ids = probs.max(-1)
    return [ID2LABEL[i] for i in ids.tolist()], conf.tolist()


def detect(model, tokenizer, text):
    """Raw string -> list of {type, text, start, end, score} PII entities."""
    matches = list(re.finditer(r"\S+", text))
    if not matches:
        return []
    words = [m.group() for m in matches]
    labels, conf = predict_words(model, tokenizer, words)
    ents = []
    for typ, s, e in sorted(spans_from_bio(labels), key=lambda x: x[1]):
        start, end = matches[s].start(), matches[e - 1].end()
        while end > start and text[end - 1] in ".,;:!?)\"'": end -= 1  # drop attached punctuation
        if typ == "PHONE_NUM" and text[start:end].count("(") > text[start:end].count(")") and text[end:end + 1] == ")":
            end += 1
        ents.append({"type": typ, "text": text[start:end], "start": start, "end": end,
                     "score": round(min(conf[s:e]), 4)})
    return ents
