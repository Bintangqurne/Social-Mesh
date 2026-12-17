# %% [markdown]
# # Training deteksi judol (Kaggle)
#
# **Add Input:** dataset `judol-train` (berkas `judged.csv` dan `silver.csv` dari `data/export/judol-train/`).
# **Accelerator:** GPU T4. **Internet:** On (untuk mengunduh `indolem/indobertweet-base-uncased`).
#
# Target multi-label: `judol_promo`, `judol_diskusi`, `judol_partisipasi`.
# Ambang tiap label dipilih di **val**, lalu dilaporkan sekali di **test**. Baseline TF-IDF dicetak berdampingan.
# Hasil: `/kaggle/working/judol-model/` (bobot, tokenizer, `config.json`, `test-predictions.csv`).

# %%
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import unicodedata

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from scipy.sparse import hstack
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

# ---- pengaturan ----
MODEL_NAME = os.environ.get("JUDOL_MODEL", "indolem/indobertweet-base-uncased")
USE_SILVER = os.environ.get("JUDOL_USE_SILVER", "0") == "1"  # tambah silver.csv (tebakan model yang sudah dicek) ke train
EPOCHS = int(os.environ.get("JUDOL_EPOCHS", "3"))
MAX_LEN, BATCH, EVAL_BATCH = 128, 16, 128
LR_ENCODER, LR_HEAD, WARMUP = 2e-5, 3e-5, 0.06
MIN_PRECISION = 0.80  # ambang dipilih di val: presisi minimal ini dengan recall tertinggi
SMOKE = int(os.environ.get("JUDOL_SMOKE", "0"))  # > 0: pakai hanya sekian baris per split (uji cepat)
SEED = 20261012

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working")) / "judol-model"
TARGETS = ["judol_promo", "judol_diskusi", "judol_partisipasi"]

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("device:", device, "| model:", MODEL_NAME, "| silver:", USE_SILVER, "| epochs:", EPOCHS)

# %%
URL = re.compile(r"https?://\S+|www\.\S+")


def normalise(text):
    """NFKC membuka huruf hias (𝐆𝐀𝐉𝐀𝐇𝟏𝟑𝟖 -> GAJAH138) yang sering dipakai iklan judol; URL diganti satu token."""
    text = unicodedata.normalize("NFKC", text or "")
    text = URL.sub(" <url> ", text)
    return " ".join(text.split())


def find_file(name):
    hits = sorted(INPUT.rglob(name))
    if not hits:
        sys.exit(f"{name} tidak ditemukan di {INPUT}: pasang dataset judol-train lewat Add Input.")
    return hits[0]


def read_rows(path):
    csv.field_size_limit(10 ** 9)
    with open(path, encoding="utf-8", newline="") as stream:
        return [{"id": r["id"], "platform": r["platform"], "text": normalise(r["text"]), "split": r["split"],
                 "y": [int(r[t]) for t in TARGETS]} for r in csv.DictReader(stream)]


rows = read_rows(find_file("judged.csv"))
train = [r for r in rows if r["split"] == "train"]
val = [r for r in rows if r["split"] == "val"]
test = [r for r in rows if r["split"] == "test"]
if USE_SILVER:
    extra = read_rows(find_file("silver.csv"))
    train += extra
    print(f"silver ditambahkan ke train: {len(extra):,} baris")
if SMOKE:
    random.shuffle(train)
    positives = [r for r in train if any(r["y"])][:SMOKE // 2]
    train = positives + [r for r in train if not any(r["y"])][:SMOKE]
    val, test = val[:SMOKE * 4], test[:SMOKE * 4]
random.shuffle(train)


def labels_of(part):
    return np.array([r["y"] for r in part], dtype=np.float32)


y_train, y_val, y_test = labels_of(train), labels_of(val), labels_of(test)
for name, part, y in (("train", train, y_train), ("val", val, y_val), ("test", test, y_test)):
    print(f"{name:5s} {len(part):6,} baris | " + " | ".join(f"{t}: {int(y[:, i].sum()):,}" for i, t in enumerate(TARGETS)))

# %% [markdown]
# ## Metrik
# Ambang dipilih di val: presisi >= 0,80 dengan recall tertinggi. Kalau tidak ada ambang yang mencapainya, dipakai ambang F1 terbaik
# dan label itu ditandai `memenuhi_presisi: False` (belum layak dipakai otomatis).

# %%
def precision_recall(y, predicted):
    hit = int((predicted & (y == 1)).sum())
    predicted_n, actual = int(predicted.sum()), int((y == 1).sum())
    precision = hit / predicted_n if predicted_n else 0.0
    recall = hit / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, hit, predicted_n, actual


def choose_threshold(y, score):
    best_floor, best_f1 = None, (0.5, -1.0)
    for t in np.arange(0.05, 0.96, 0.01):
        precision, recall, f1, *_ = precision_recall(y, score >= t)
        if f1 > best_f1[1]:
            best_f1 = (float(t), f1)
        if precision >= MIN_PRECISION and (best_floor is None or recall > best_floor[1]):
            best_floor = (float(t), recall)
    return (round(best_floor[0], 2), True) if best_floor else (round(best_f1[0], 2), False)


def report(name, scores_val, scores_test):
    """Pilih ambang di val, laporkan di test. Mengembalikan dict untuk config.json."""
    result = {}
    print(f"\n=== {name} (ambang dari val, angka dari test) ===")
    for i, target in enumerate(TARGETS):
        threshold, meets = choose_threshold(y_val[:, i], scores_val[:, i])
        precision, recall, f1, hit, predicted_n, actual = precision_recall(y_test[:, i], scores_test[:, i] >= threshold)
        ap = float(average_precision_score(y_test[:, i], scores_test[:, i])) if y_test[:, i].sum() else float("nan")
        by_platform = {}
        for platform in sorted({r["platform"] for r in test}):
            mask = np.array([r["platform"] == platform for r in test])
            if y_test[mask, i].sum() or (scores_test[mask, i] >= threshold).sum():
                p, r, _, h, pn, a = precision_recall(y_test[mask, i], scores_test[mask, i] >= threshold)
                by_platform[platform] = {"precision": round(p, 3), "recall": round(r, 3), "benar": h, "ditebak": pn, "sebenarnya": a}
        result[target] = {"ambang": threshold, "memenuhi_presisi": meets, "precision": round(precision, 3), "recall": round(recall, 3),
                          "f1": round(f1, 3), "average_precision": round(ap, 3), "benar": hit, "ditebak": predicted_n, "sebenarnya": actual,
                          "per_platform": by_platform}
        flag = "" if meets else "  [presisi val < 0,80: belum layak otomatis]"
        print(f"{target:18s} t={threshold:.2f} P={precision:.2f} R={recall:.2f} F1={f1:.2f} AP={ap:.2f}  ({hit}/{predicted_n} benar, {actual} sebenarnya){flag}")
        for platform, v in by_platform.items():
            print(f"    {platform:13s} P={v['precision']:.2f} R={v['recall']:.2f} ({v['benar']}/{v['ditebak']}, {v['sebenarnya']} sebenarnya)")
    return result

# %% [markdown]
# ## Baseline: TF-IDF + logistic regression
# Cepat dan tanpa GPU. Kalau transformer tidak jelas lebih baik dari ini, baseline lebih murah dipakai.

# %%
started = time.time()
word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300_000)
char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True, max_features=400_000)
train_texts = [r["text"].lower() for r in train]
x_train = hstack([word.fit_transform(train_texts), char.fit_transform(train_texts)]).tocsr()


def tfidf_matrix(part):
    texts = [r["text"].lower() for r in part]
    return hstack([word.transform(texts), char.transform(texts)]).tocsr()


x_val, x_test = tfidf_matrix(val), tfidf_matrix(test)
tfidf_val, tfidf_test = np.zeros_like(y_val), np.zeros_like(y_test)
for i, target in enumerate(TARGETS):
    if y_train[:, i].sum() < 2:
        continue
    model = LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(x_train, y_train[:, i])
    tfidf_val[:, i], tfidf_test[:, i] = model.predict_proba(x_val)[:, 1], model.predict_proba(x_test)[:, 1]
baseline_report = report("TF-IDF", tfidf_val, tfidf_test)
print(f"baseline selesai dalam {time.time() - started:.0f} detik")

# %% [markdown]
# ## Transformer

# %%
class Classifier(torch.nn.Module):
    def __init__(self, name, n_labels):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        self.dropout = torch.nn.Dropout(0.1)
        self.head = torch.nn.Linear(self.encoder.config.hidden_size, n_labels)

    def forward(self, **batch):
        return self.head(self.dropout(self.encoder(**batch).last_hidden_state[:, 0]))


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = Classifier(MODEL_NAME, len(TARGETS)).to(device)
use_amp = device.type == "cuda"


def encode(texts):
    batch = tokenizer(texts, truncation=True, max_length=MAX_LEN, padding=True, return_tensors="pt")
    return {k: v.to(device) for k, v in batch.items()}


def predict(part):
    model.eval()
    texts = [r["text"] for r in part]
    order = np.argsort([len(t) for t in texts])  # panjang serupa bersama: padding lebih sedikit
    out = np.zeros((len(texts), len(TARGETS)), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, len(texts), EVAL_BATCH):
            index = order[start:start + EVAL_BATCH]
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(**encode([texts[i] for i in index]))
            out[index] = torch.sigmoid(logits.float()).cpu().numpy()
    return out


positives = y_train.sum(axis=0)
pos_weight = torch.tensor([math.sqrt((len(train) - p) / p) if p else 1.0 for p in positives], dtype=torch.float32, device=device)
loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": LR_ENCODER},
                               {"params": model.head.parameters(), "lr": LR_HEAD}], weight_decay=0.01)
steps = math.ceil(len(train) / BATCH) * EPOCHS
scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * WARMUP), steps)
scaler = torch.amp.GradScaler(enabled=use_amp)
print("pos_weight:", [round(float(w), 2) for w in pos_weight], "| langkah:", steps)

# %%
OUT.mkdir(parents=True, exist_ok=True)
best_score, history = -1.0, []
for epoch in range(1, EPOCHS + 1):
    model.train()
    order = np.random.permutation(len(train))
    running, started = 0.0, time.time()
    for step, start in enumerate(range(0, len(train), BATCH), 1):
        index = order[start:start + BATCH]
        targets = torch.tensor(y_train[index], device=device)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(**encode([train[i]["text"] for i in index]))
        loss = loss_fn(logits.float(), targets)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running += float(loss)
        if step % 200 == 0:
            print(f"  epoch {epoch} langkah {step:,}/{math.ceil(len(train) / BATCH):,} loss {running / step:.4f} ({time.time() - started:.0f}s)", flush=True)
    val_scores = predict(val)
    aps = [float(average_precision_score(y_val[:, i], val_scores[:, i])) for i in range(len(TARGETS)) if y_val[:, i].sum()]
    mean_ap = float(np.mean(aps)) if aps else 0.0
    history.append({"epoch": epoch, "loss": round(running / max(1, step), 4), "val_mean_ap": round(mean_ap, 4)})
    print(f"epoch {epoch}: loss {running / max(1, step):.4f} | val mean AP {mean_ap:.3f}")
    if mean_ap > best_score:  # simpan epoch terbaik menurut val, bukan epoch terakhir
        best_score = mean_ap
        torch.save(model.state_dict(), OUT / "weights.pt")

# %% [markdown]
# ## Hasil di test
# Bobot yang dipakai adalah epoch terbaik menurut val. Test hanya disentuh di sini.

# %%
model.load_state_dict(torch.load(OUT / "weights.pt", map_location=device))
encoder_val, encoder_test = predict(val), predict(test)
encoder_report = report("Transformer", encoder_val, encoder_test)

print("\n=== Ringkasan test (F1 / AP) ===")
for target in TARGETS:
    b, e = baseline_report[target], encoder_report[target]
    print(f"{target:18s} TF-IDF F1 {b['f1']:.2f} AP {b['average_precision']:.2f} | Transformer F1 {e['f1']:.2f} AP {e['average_precision']:.2f} "
          f"| contoh positif di test: {e['sebenarnya']}")
print("Catatan: jumlah positif di test kecil (terutama partisipasi), jadi selisih beberapa poin belum tentu nyata.")

# %%
tokenizer.save_pretrained(OUT)
model.encoder.config.save_pretrained(OUT / "base")
config = {"model": MODEL_NAME, "targets": TARGETS, "max_len": MAX_LEN, "epochs": EPOCHS, "use_silver": USE_SILVER, "smoke": SMOKE,
          "normalise": "NFKC + URL -> <url> + whitespace", "min_precision_on_val": MIN_PRECISION,
          "rows": {"train": len(train), "val": len(val), "test": len(test)}, "history": history,
          "transformer": encoder_report, "tfidf_baseline": baseline_report}
(OUT / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding="utf-8")
with open(OUT / "test-predictions.csv", "w", encoding="utf-8", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(["id", "platform", "text", *TARGETS, *[f"score_{t}" for t in TARGETS], *[f"pred_{t}" for t in TARGETS]])
    for n, row in enumerate(test):
        predicted = [int(encoder_test[n, i] >= encoder_report[t]["ambang"]) for i, t in enumerate(TARGETS)]
        writer.writerow([row["id"], row["platform"], row["text"], *row["y"], *[round(float(s), 4) for s in encoder_test[n]], *predicted])
print("tersimpan di", OUT, "->", sorted(p.name for p in OUT.iterdir()))
