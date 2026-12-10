"""Simple web app: type text, see the PII the model finds.

Usage: python app.py     (then open the http://127.0.0.1:7860 link it prints)
"""
import gradio as gr
from transformers import AutoTokenizer, AutoModelForTokenClassification
from pii_common import detect

tok = AutoTokenizer.from_pretrained("model")
model = AutoModelForTokenClassification.from_pretrained("model")


def analyse(text):
    ents = detect(model, tok, text or "")
    # HighlightedText wants the text as pieces: (piece, label or None)
    pieces, pos, redacted = [], 0, ""
    for e in ents:
        pieces += [(text[pos:e["start"]], None), (e["text"], e["type"])]
        redacted += text[pos:e["start"]] + f"[{e['type']}]"
        pos = e["end"]
    pieces.append((text[pos:], None))
    redacted += text[pos:]
    table = [[e["type"], e["text"], f"{e['score']:.2f}"] for e in ents]
    return pieces, table, redacted


with gr.Blocks(title="PII Detector") as demo:
    gr.Markdown("# PII Detector\nType or paste text and press **Detect**.")
    inp = gr.Textbox(label="Text", lines=5,
                     value="Hi, I am Priya Sharma. Call me on 0412 345 678 or mail priya.sharma@gmail.com.")
    btn = gr.Button("Detect", variant="primary")
    out_hl = gr.HighlightedText(label="Detected PII")
    out_tbl = gr.Dataframe(headers=["Type", "Text", "Confidence"], label="Details")
    out_red = gr.Textbox(label="Redacted text")
    btn.click(analyse, inp, [out_hl, out_tbl, out_red])
    inp.submit(analyse, inp, [out_hl, out_tbl, out_red])

if __name__ == "__main__":
    demo.launch()
