# %% [markdown]
# # Prediksi judol (Kaggle atau laptop)
#
# Memakai model hasil `train_judol` (folder `judol-model`: `weights.pt`, `config.json`, tokenizer, `base/`) untuk memberi skor
# `judol_promo`, `judol_diskusi`, `judol_partisipasi` pada teks baru.
#
# **Add Input di Kaggle:** (1) dataset model `judol-model` (isi folder `data/export/results/judol-model/`),
# (2) dataset berisi berkas yang mau diprediksi: `.csv`, `.csv.gz`, atau `.jsonl` dengan kolom teks (default `text`) dan kolom id (default `id`).
# Accelerator: GPU T4 (CPU juga jalan, hanya lambat).
#
# Hasil: `/kaggle/working/judol-predictions.csv` dengan kolom `id`, skor tiap label, dan `pred_*` (1 bila skor >= ambang dari `config.json`).
#
# Yang perlu diingat:
# - Ambang berasal dari val saat training. Label yang `memenuhi_presisi: false` di `config.json` ditandai `layak=False` dan sebaiknya
#   dibaca sebagai skor, bukan keputusan otomatis.
# - Model dilatih pada komentar teks; chat live YouTube (`youtube-live`) hampir tidak terdeteksi untuk `judol_promo` pada test.
# - Hasil adalah tebakan model, bukan label manusia.

# %%
import csv
import gzip
import json
import os
from pathlib import Path
import sys
import time
import unicodedata
import re

import numpy as np
import torch
from transformers import AutoConfig, AutoModel, AutoTokenizer

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
DATA_FILE = os.environ.get("JUDOL_DATA", "")      # kosong: ambil berkas data pertama di INPUT selain folder model
TEXT_COLUMN = os.environ.get("JUDOL_TEXT", "text")
ID_COLUMN = os.environ.get("JUDOL_ID", "id")
LIMIT = int(os.environ.get("JUDOL_LIMIT", "0"))     # > 0: hanya sekian baris pertama (uji cepat)
MAX_LEN, BATCH = 128, 128
URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@[\w.]+")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device)

# %%
def normalise(text):
    """Sama persis dengan train_judol.py: NFKC (membuka huruf hias), URL jadi satu token, spasi dirapikan. @mention disamarkan seperti data latih."""
    text = unicodedata.normalize("NFKC", MENTION.sub("@user", text or ""))
    text = URL.sub(" <url> ", text)
    return " ".join(text.split())


def find_model_dir():
    hits = sorted(INPUT.rglob("weights.pt"))
    if not hits:
        sys.exit(f"weights.pt tidak ditemukan di {INPUT}: pasang dataset judol-model lewat Add Input.")
    return hits[0].parent


def find_data_file(model_dir):
    if DATA_FILE:
        return Path(DATA_FILE)
    for pattern in ("*.csv", "*.csv.gz", "*.jsonl"):
        for path in sorted(INPUT.rglob(pattern)):
            if model_dir not in path.parents and path.name != "test-predictions.csv":
                return path
    sys.exit(f"berkas data (.csv/.csv.gz/.jsonl) tidak ditemukan di {INPUT}")


def read_rows(path):
    csv.field_size_limit(10 ** 9)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        if ".jsonl" in path.suffixes:
            for number, line in enumerate(stream):
                if line.strip():
                    row = json.loads(line)
                    yield str(row.get(ID_COLUMN, number)), row.get(TEXT_COLUMN) or ""
        else:
            for number, row in enumerate(csv.DictReader(stream)):
                yield str(row.get(ID_COLUMN, number)), row.get(TEXT_COLUMN) or ""


model_dir = find_model_dir()
config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
targets = config["targets"]
thresholds = {t: config["transformer"][t]["ambang"] for t in targets}
usable = {t: config["transformer"][t]["memenuhi_presisi"] for t in targets}
print("model:", model_dir, "| label:", targets)
print("ambang:", thresholds, "| layak otomatis:", usable)

# %%
class Classifier(torch.nn.Module):
    def __init__(self, base_config, n_labels):
        super().__init__()
        self.encoder = AutoModel.from_config(base_config)
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, n_labels)

    def forward(self, **batch):
        return self.head(self.dropout(self.encoder(**batch).last_hidden_state[:, 0]))


base = model_dir / "base"
model = Classifier(AutoConfig.from_pretrained(base if base.exists() else config["model"]), len(targets))
model.load_state_dict(torch.load(model_dir / "weights.pt", map_location="cpu"))
model = model.to(device).eval()
if device.type == "cuda":
    model = model.half()
tokenizer = AutoTokenizer.from_pretrained(model_dir)


def score(texts):
    order = np.argsort([len(t) for t in texts])  # panjang serupa bersama: padding lebih sedikit
    out = np.zeros((len(texts), len(targets)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), BATCH):
            index = order[start:start + BATCH]
            batch = tokenizer([texts[i] for i in index], truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in batch.items()})
            out[index] = torch.sigmoid(logits.float()).cpu().numpy()
    return out

# %%
data_file = find_data_file(model_dir)
print("data:", data_file)
OUT.mkdir(parents=True, exist_ok=True)
destination = OUT / "judol-predictions.csv"
started, done, flagged = time.time(), 0, {t: 0 for t in targets}
with open(destination, "w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["id", *[f"score_{t}" for t in targets], *[f"pred_{t}" for t in targets]])
    ids, texts = [], []

    def flush():
        global done
        if not ids:
            return
        scores = score(texts)
        for n, row_id in enumerate(ids):
            flags = [int(scores[n, i] >= thresholds[t]) for i, t in enumerate(targets)]
            for t, flag in zip(targets, flags):
                flagged[t] += flag
            writer.writerow([row_id, *[round(float(s), 4) for s in scores[n]], *flags])
        done += len(ids)
        ids.clear()
        texts.clear()
        print(f"  {done:,} baris, {done / (time.time() - started):.0f} baris/detik", flush=True)

    for row_id, text in read_rows(data_file):
        ids.append(row_id)
        texts.append(normalise(text))
        if len(ids) >= 5_000:
            flush()
        if LIMIT and done + len(ids) >= LIMIT:
            break
    flush()

print(f"selesai: {done:,} baris -> {destination}")
for t in targets:
    note = "" if usable[t] else "  (belum layak otomatis: baca sebagai skor)"
    print(f"  {t:18s} ditandai {flagged[t]:,} ({flagged[t] / max(1, done):.1%}){note}")
