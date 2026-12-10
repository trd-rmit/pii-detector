# PII Detector

A small model that finds personal information (PII) in text. It is DistilBERT fine-tuned for
token classification on `pii_dataset.csv`, with a simple web app to try it.

## Results

Scored on 445 test essays that the model never saw during training (`python compare.py`,
11 Dec 2026). "Original" is `distilbert-base-cased` before training, with a random label layer.
"Trained" is the same model after 2 epochs of fine-tuning (about 5 minutes on a GPU).

| | Original | Trained |
|---|---|---|
| **Overall F1** | 0.005 | **0.979** |
| **Token-level F5** (recall-weighted) | 0.037 | **0.990** |

```
                           ORIGINAL                      TRAINED
type             precision    recall        f1 precision    recall        f1  support
NAME_STUDENT         0.003     0.024     0.005     0.992     0.991     0.991     1194
EMAIL                0.004     0.703     0.009     0.969     0.997     0.983      377
STREET_ADDRESS       0.000     0.000     0.000     0.975     0.924     0.949      341
PHONE_NUM            0.000     0.000     0.000     0.959     0.947     0.953      246
USERNAME             0.000     0.047     0.001     0.976     0.953     0.964       85
URL_PERSONAL         0.000     0.000     0.000     1.000     0.972     0.986       71
micro_avg            0.003     0.129     0.005     0.982     0.975     0.979     2314
```

The original model's scores are random guesses. Its EMAIL recall of 0.703 comes with a
precision of 0.004, which means it labelled almost everything as an email.

It detects 6 types: `NAME_STUDENT` (person names), `EMAIL`, `STREET_ADDRESS`, `PHONE_NUM`,
`USERNAME`, `URL_PERSONAL`.

## Folder layout

```
Downloads\archive\
├── pii_dataset.csv          the dataset (4,434 labelled essays)
└── pii_detector\
    ├── prepare_data.py      splits the CSV into train / val / test
    ├── train.py             fine-tunes DistilBERT
    ├── evaluate.py          scores the model and a regex baseline on the test set
    ├── compare.py           original model vs trained model, side by side
    ├── predict.py           try sentences in the terminal
    ├── app.py               web app (Gradio)
    ├── pii_common.py        shared code: labels, metrics, regex baseline, detection
    ├── data\                created by prepare_data.py
    └── model\               created by train.py (the trained model)
```

## All the commands, in order

Run these in **Command Prompt** (`cmd`).

### 1. Go to the folder

```
cd C:\Users\trd\Downloads\archive\pii_detector
```

### 2. Check Python (3.10 or newer)

```
python --version
```

### 3. Create and activate a virtual environment

Only create it once. Activate it every time you open a new Command Prompt.

```
python -m venv .venv
.venv\Scripts\activate
```

The prompt should now start with `(.venv)`.

### 4. Install the libraries

```
pip install torch transformers pandas
```

### 5. Split the data

```
python prepare_data.py --csv ..\pii_dataset.csv --out data
```

Expected output: `documents per split: {'train': 3553, 'val': 436, 'test': 445}`

If you cloned this from GitHub, the dataset is inside the repository folder, so use
`python prepare_data.py --csv pii_dataset.csv --out data` instead.

The split is by person name, so the same person never appears in two splits.

### 6. Check the graphics card

```
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

If the second command prints `False`, PyTorch is the CPU-only build. To use the GPU, open
https://pytorch.org/get-started/locally/ , choose Stable / Windows / Pip / Python / newest CUDA,
and run:

```
pip uninstall -y torch
pip3 install torch --index-url <the URL shown on that page>
```

Training also works on CPU, but takes over an hour instead of about 5 minutes.

### 7. Quick test run (80 essays, about a minute)

```
python train.py --limit 80 --epochs 1 --out model_test
```

The first run downloads `distilbert-base-cased` (about 260 MB) into
`C:\Users\trd\.cache\huggingface\hub`. Scores of 0.000 are normal here, because 80 essays are
too few to learn from. This step only checks that everything runs. You can delete `model_test`.

### 8. Full training

```
python train.py --epochs 2 --out model
```

Expected: `3553 train docs -> 8112 windows`, 1,014 steps, loss falling from about 0.75 to
under 0.01, and a validation table after each epoch. The best model is saved to `model\`.

Result on 10 Dec 2026 (validation set, after epoch 2):

```
type             precision    recall        f1  support
NAME_STUDENT         0.992     0.985     0.988     1069
EMAIL                0.979     1.000     0.990      380
STREET_ADDRESS       0.985     0.950     0.967      341
PHONE_NUM            0.967     0.964     0.966      247
USERNAME             0.986     0.934     0.959       76
URL_PERSONAL         0.970     0.956     0.963       68
micro_avg            0.985     0.977     0.981     2181
token-level F5 (recall-weighted): 0.9897
```

Other options: `--base` (another model, e.g. `microsoft/deberta-v3-small`), `--batch`, `--lr`,
`--max_length`, `--stride`.

### 9. Score on the test set

```
python evaluate.py
```

Prints the regex baseline, the trained model's scores on the 445 unseen test essays, and the
first 10 mistakes. (Not yet run on this PC.) For reference, the regex baseline alone finds only
about 29% of the PII, because it cannot detect names, addresses or usernames.

### 9b. Compare the original model with the trained one

```
python compare.py
```

Scores the untrained `distilbert-base-cased` (with a random label layer, as it was before
training) and your trained model side by side on the test set. Add `--limit 100` for a faster run.

### 10. Try your own sentences

```
python predict.py
```

Type a sentence at the `text>` prompt. An empty line quits. Example:

```
Hi, I am Priya Sharma. Call me on 0412 345 678 or mail priya.sharma@gmail.com. I live at 12 George Street.
```

Or pass the text directly: `python predict.py "My name is Jane Doe"`

### 11. Run the web app

```
pip install gradio
python app.py
```

Open http://127.0.0.1:7860 in a browser. Press Ctrl+C in the Command Prompt to stop it.

To run it fully offline, with no usage statistics and no contact with Hugging Face:

```
set GRADIO_ANALYTICS_ENABLED=False
set HF_HUB_OFFLINE=1
python app.py
```

## Next time (everything already installed and trained)

```
cd C:\Users\trd\Downloads\archive\pii_detector
.venv\Scripts\activate
python app.py
```

## How it works, briefly

- **Task:** token classification (NER). Each word gets one of 13 labels: `O` (not PII), or
  `B-TYPE` / `I-TYPE` for the first / following words of a PII item.
- **Model:** DistilBERT already understands English. Training adds and teaches a final layer
  for the 13 labels.
- **Sub-words:** DistilBERT splits words into pieces. The label goes on the first piece of
  each word and the rest are ignored.
- **Windows:** essays are cut into overlapping chunks of 256 pieces (64 shared) so long texts fit.
- **Metrics:** precision = of what it flagged, how much was really PII. Recall = of the real
  PII, how much it found. F1 combines both. F5 weights recall more, because missing PII is
  worse than a false alarm.
- **Detection on new text:** split on spaces, label each word, join `B-`/`I-` words into one
  item, trim trailing punctuation.

## Privacy

- With `python app.py`, text stays on this PC. `127.0.0.1` means "this computer", and the model
  is loaded from the local `model` folder.
- `demo.launch(share=True)` is different: text passes through Gradio's relay server. Keep it as
  `demo.launch()` for local-only use.

## Limitations

- Trained on synthetic essays. Expect lower accuracy on real emails, chats, logs and forms.
- Only the 6 types above. It has never seen credit cards, dates of birth, ID or tax numbers.
- Names are labelled `NAME_STUDENT` because that is the dataset's label name.
- Before any work use: test on real examples, check the dataset's licence, and do not log input text.

## Troubleshooting

- **`Could not create share link`** (only with `share=True`): antivirus may have removed Gradio's
  `frpc` helper (check Windows Security > Protection history), the network may block tunnels,
  or Gradio's share service may be down (https://status.gradio.app). The local link still works.
- **`HF_TOKEN` warning:** harmless. It only means the download was done without an account.
- **"MISSING classifier.weight" in the load report during training:** expected. That is the new,
  untrained label layer.
- **Training is very slow (eta 60+ minutes):** PyTorch is on the CPU. See step 6.
