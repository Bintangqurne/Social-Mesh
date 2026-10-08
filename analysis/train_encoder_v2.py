#!/usr/bin/env python3
"""Second encoder: learn from the blind audit, set thresholds on the corpus's real distribution, measure on held-out rows.

  python train_encoder_v2.py prepare    pool sizes + first-model scores on the audit rows, then the baselines
  python train_encoder_v2.py train      fine-tune from the first model on labelled sample + audit-train rows
  python train_encoder_v2.py evaluate   compare every variant on audit-test, write analysis/models/encoder-v2/config.json
  python train_encoder_v2.py score-encoder [--platforms x,threads,tiktok]   encoder scores (YouTube: kaggle/tag_youtube.py)
  python train_encoder_v2.py score-tfidf                                    TF-IDF scores for every message
  python train_encoder_v2.py compose    final labels -> data/corpus/labels-v2.jsonl (label_source "model-v2")

Why a second model. The first one was measured on a sample enriched with gambling and abuse, so its precision
looked far better than it is on the corpus (audit_encoder.py). Here the audit rows are split by text into
  train 50%  joins the training data (three copies, so real-distribution negatives carry weight)
  cal   25%  picks each label's threshold
  test  25%  is only ever used to report
and every precision/recall is weighted back to the corpus: an audit row drawn from a pool of N rows with n sampled
stands for N/n rows (Horvitz-Thompson), so a number here estimates what tagging the whole corpus would give.

TEMPLAT is not learned: it means "this text is repeated", which a text-only model cannot see. It comes from
cluster_size instead (see TEMPLAT_MIN_COPIES).
Run with the GPU venv: node scripts/py.mjs run analysis/.venv-gpu analysis/train_encoder_v2.py <command>
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import zlib

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from transformers import AutoTokenizer

import audit_encoder as audit
import train_encoder as v1
import train_silver as silver

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

CORPUS = silver.CORPUS
V1_DIR = v1.MODEL_DIR
V2_DIR = V1_DIR.parent / "encoder-v2"
POOLS = audit.AUDIT / "pool-sizes.json"
V1_SCORES = audit.AUDIT / "scores-v1.json"
V2_SCORES = audit.AUDIT / "scores-v2.json"
REPORT = CORPUS / "encoder-v2-report.json"
ENCODER_SCORES = CORPUS / "scores-v2-encoder.jsonl"  # x, threads, tiktok: scored on this machine
TFIDF_SCORES = CORPUS / "scores-v2-tfidf.jsonl"  # every platform
KAGGLE_SCORES = CORPUS / "scores-v2-youtube"  # part-NNN.jsonl from the Kaggle run (youtube, youtube-live)
SCORE_LABELS = CORPUS / "scores-v2-labels.json"  # label order of the TF-IDF score file
LABELS_OUT = CORPUS / "labels-v2.jsonl"
LABEL_SOURCE = "model-v2"
NOT_LEARNED = {"TEMPLAT"}
TEMPLAT_MIN_COPIES = 2  # a text posted at least this often is TEMPLAT (the rule every labelling round followed)
AUDIT_COPIES = 3
MIN_PRECISION = silver.MIN_PRECISION
GRID = [round(0.10 + 0.02 * i, 2) for i in range(45)]  # 0.10 .. 0.98
MIN_PREDICTED, MIN_CORRECT = 10, 6  # a threshold needs this many calibration rows behind it
CANDIDATES = ("v2", "v2+tfidf", "tfidf")  # compared on the cal/test split; the first model is only shown for reference
SHIPPED = "v2+tfidf"  # mean of the encoder's and the TF-IDF model's probability
SHIP_PRECISION = 0.70  # stricter than MIN_PRECISION: the threshold is chosen on the rows it is reported on
# Set by hand where reading tagged rows contradicted the calibrated threshold. JUDOL_PROMO calibrated to 0.38, but
# nearly every Threads and TikTok row between 0.38 and 0.9 was not gambling (the audit holds only ~27 real promo
# rows, too few to see that), e.g. a "link in bio" spam posted 242 times at 0.82. From 0.9 up the rows are promos.
THRESHOLD_OVERRIDE = {"JUDOL_PROMO": 0.90}


def part_of(text):
    """Identical texts always land in the same part, so nothing leaks from train into cal or test."""
    bucket = zlib.crc32(text[:80].encode("utf-8")) % 100
    return "train" if bucket < 50 else "cal" if bucket < 75 else "test"


def load_audit():
    judged = audit.judged()
    rows = []
    for row in audit.read_sample():
        mine = judged.get(row["message_id"])
        if not mine or "UNCERTAIN" in mine["labels"]:
            continue
        text = silver.normalise(row["text"])
        scores = json.loads(row["model_scores"])
        pools = {"random"} | {l for l in row["model_labels"].split("|") if l in {"TOXIC", "TEMPLAT", "KEKERASAN", "JUDOL_PROMO"}}
        pools |= {l for l in ("SARA", "TUDUHAN") if scores.get("~" + l, 0) >= audit.CANDIDATE_MIN}
        rows.append({"id": row["message_id"], "platform": row["platform"], "text": text, "part": part_of(text),
                     "labels": [l for l in mine["labels"] if l not in silver.SKIP | NOT_LEARNED],
                     "stratum": row["stratum"], "pools": pools, "copies": int(row["cluster_size"] or 1)})
    return rows


def pool_sizes():
    """Rows in the corpus that each audit pool was drawn from, per platform."""
    if POOLS.exists():
        return json.loads(POOLS.read_text(encoding="utf-8"))
    sizes = {p: Counter() for p in audit.PLATFORMS}
    for path in audit.ENCODER_FILES:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                platform = audit.prefix(record["message_id"])
                if platform not in sizes:
                    continue
                sizes[platform]["random"] += 1
                for label, kind in audit.STRATA:
                    hit = label in record["labels"] if kind == "written" else record.get("other_scores", {}).get(label, 0) >= audit.CANDIDATE_MIN
                    sizes[platform][label] += bool(hit)
    POOLS.write_text(json.dumps(sizes, indent=2), encoding="utf-8")
    return sizes


def corpus_weights(rows):
    """How many corpus rows each audit row stands for: 1 / (chance it was drawn by any pool it belongs to)."""
    sizes = pool_sizes()
    drawn = Counter((r["platform"], r["stratum"]) for r in rows)
    weights = []
    for r in rows:
        missed = 1.0
        for pool in r["pools"]:
            total = sizes[r["platform"]].get(pool, 0)
            if total:
                missed *= 1.0 - min(1.0, drawn[(r["platform"], pool)] / total)
        weights.append(1.0 / max(1.0 - missed, 1e-9))
    return np.array(weights)


def weighted(truth, predicted, weight):
    hit = float((weight * (predicted & truth)).sum())
    called, real = float((weight * predicted).sum()), float((weight * truth).sum())
    return {"precision": round(hit / called, 3) if called else None, "recall": round(hit / real, 3) if real else None,
            "predictedRows": int(predicted.sum()), "correctRows": int((predicted & truth).sum())}


def interval(truth, predicted, weight, groups, rounds=400):
    """Bootstrap over audit rows, resampled inside each (platform, stratum) so the sampling design is kept."""
    rng = np.random.RandomState(v1.SEED)
    members = [np.where(groups == g)[0] for g in np.unique(groups)]
    seen = {"precision": [], "recall": []}
    for _ in range(rounds):
        pick = np.concatenate([rng.choice(m, len(m)) for m in members])
        result = weighted(truth[pick], predicted[pick], weight[pick])
        for key in seen:
            if result[key] is not None:
                seen[key].append(result[key])
    return {key: [round(float(np.percentile(v, 10)), 2), round(float(np.percentile(v, 90)), 2)] if v else None for key, v in seen.items()}


def calibrate(truth, score, weight, floor=MIN_PRECISION):
    """Walk down from the strictest threshold while corpus-weighted precision holds the floor.

    Returns the lowest threshold reached that way, or None when even the strictest supported one fails. Walking
    down (rather than taking the first threshold that passes) keeps one lucky dip from choosing a loose threshold.
    """
    chosen = None
    for t in reversed(GRID):
        predicted = score >= t
        if predicted.sum() < MIN_PREDICTED or (predicted & truth).sum() < MIN_CORRECT:
            continue  # too few rows to judge this threshold
        if weighted(truth, predicted, weight)["precision"] < floor:
            break
        chosen = t
    return chosen


def score_with(model_dir, texts, device):
    report = json.loads((model_dir / "config.json").read_text(encoding="utf-8")) if (model_dir / "config.json").exists() else None
    names = report["labelNames"] if report else json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
    base = report["model"] if report else json.loads((model_dir / "base.json").read_text(encoding="utf-8"))
    model = v1.Classifier(base, len(names)).to(device)
    model.load_state_dict(torch.load(model_dir / "weights.pt", map_location=device))
    scores = v1.predict(model, AutoTokenizer.from_pretrained(model_dir), texts, device)
    del model
    torch.cuda.empty_cache()
    return names, scores


def cached_scores(path, model_dir, rows, device):
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if all(r["id"] in saved["scores"] for r in rows):
            return saved["labels"], np.array([saved["scores"][r["id"]] for r in rows], dtype=np.float32)
    names, scores = score_with(model_dir, [r["text"] for r in rows], device)
    path.write_text(json.dumps({"labels": names, "scores": {r["id"]: [round(float(s), 4) for s in scores[i]] for i, r in enumerate(rows)}}), encoding="utf-8")
    return names, scores


def extra_rounds():
    """Targeted rounds (pick_round.py): training only, their sampling odds are not tracked so they never calibrate or test."""
    rows = []
    for path in sorted(audit.AUDIT.glob("round*-labels.jsonl")):
        sample = audit.AUDIT / path.name.replace("-labels.jsonl", "-sample.csv")
        judged = {json.loads(l)["message_id"]: json.loads(l)["labels"] for l in path.read_text(encoding="utf-8").splitlines() if l.strip()}
        for row in audit.csv.DictReader(sample.open(encoding="utf-8", newline="")):
            labels = judged.get(row["message_id"])
            if labels and "UNCERTAIN" not in labels:
                rows.append((silver.normalise(row["text"]), [l for l in labels if l not in silver.SKIP | NOT_LEARNED]))
    return rows


def training_rows(audit_rows):
    """(text, labels): the labelled sample without its test split, the audit-train rows in AUDIT_COPIES copies, and extra rounds."""
    sample = [(r[0], [l for l in r[3] if l not in NOT_LEARNED]) for r in silver.load_training() if r[2] != "test"]
    extra = [(r["text"], r["labels"]) for r in audit_rows if r["part"] == "train"]
    return sample + extra * AUDIT_COPIES + (extra_rounds() if not os.environ.get("NO_EXTRA_ROUNDS") else [])


def label_names(rows):
    counts = Counter(label for _, labels in rows for label in labels)
    return sorted(label for label, n in counts.items() if n >= silver.MIN_POSITIVES)


def tfidf_scores(train, labels, texts):
    transform = silver.vectorise([t for t, _ in train])
    x_train, x = transform([t for t, _ in train]), transform(texts)
    out = np.zeros((len(texts), len(labels)), dtype=np.float32)
    for i, label in enumerate(labels):
        y = np.array([label in ls for _, ls in train])
        out[:, i] = LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(x_train, y).predict_proba(x)[:, 1]
    return out


def compare(rows, labels, variants, fixed=None):
    """variants: name -> (label names, score matrix). Thresholds from 'cal', numbers from 'test'."""
    weight = corpus_weights(rows)
    cal = np.array([r["part"] == "cal" for r in rows])
    test = np.array([r["part"] == "test" for r in rows])
    report = {}
    for label in labels:
        truth = np.array([label in r["labels"] for r in rows])
        report[label] = {"realTestRows": int((truth & test).sum())}
        line = [f"{label:18s} n={int((truth & test).sum()):3d}"]
        best, best_recall = None, -1.0
        for name, (names, scores) in variants.items():
            if label not in names:
                continue
            score = scores[:, names.index(label)]
            threshold = fixed[name].get(label) if fixed and name in fixed else calibrate(truth[cal], score[cal], weight[cal])
            if threshold is None:
                report[label][name] = {"threshold": None}
                line.append(f"{name}: -")
                continue
            result = weighted(truth[test], score[test] >= threshold, weight[test])
            report[label][name] = {"threshold": threshold, **result}
            p, r = result["precision"], result["recall"]
            line.append(f"{name}: t={threshold:.2f} P={'-' if p is None else f'{p:.2f}'} R={'-' if r is None else f'{r:.2f}'} ({result['correctRows']}/{result['predictedRows']})")
            # The variant that ships is chosen on calibration rows only, so its test number stays honest.
            recall_on_cal = weighted(truth[cal], score[cal] >= threshold, weight[cal])["recall"] or 0.0
            if name in CANDIDATES and recall_on_cal > best_recall:
                best, best_recall = name, recall_on_cal
        report[label]["chosen"] = best
        print("  " + " | ".join(line) + f"  => {best or 'not written'}")
    return report


def prepare(_args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_audit()
    print(f"{len(rows)} audit rows: " + ", ".join(f"{k} {v}" for k, v in Counter(r["part"] for r in rows).items()))
    print("pool sizes:", {p: dict(c) for p, c in pool_sizes().items()})
    names1, scores1 = cached_scores(V1_SCORES, V1_DIR, rows, device)
    train = training_rows(rows)
    labels = label_names(train)
    print(f"{len(train)} training rows; labels {labels}")
    old = json.loads((V1_DIR / "config.json").read_text(encoding="utf-8"))
    as_shipped = {l: (old["thresholds"][l] if old["labels"][l]["written"] else audit.CANDIDATE_MIN if l in ("SARA", "TUDUHAN") else None) for l in names1}
    variants = {"v1-as-is": (names1, scores1), "v1-recal": (names1, scores1),
                "tfidf": (labels, tfidf_scores(train, labels, [r["text"] for r in rows]))}
    print("corpus-weighted precision / recall on audit-test (correct rows / rows the model tagged):")
    report = compare(rows, labels, variants, fixed={"v1-as-is": as_shipped})
    REPORT.write_text(json.dumps({"stage": "prepare", "labels": report}, indent=2), encoding="utf-8")


def train(args):
    torch.manual_seed(v1.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = training_rows(load_audit())
    labels = label_names(data)
    texts = [t for t, _ in data]
    y = np.array([[l in ls for l in labels] for _, ls in data], dtype=np.float32)
    old = json.loads((V1_DIR / "config.json").read_text(encoding="utf-8"))
    print(f"{len(data)} training rows; labels {labels}; device {device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(V1_DIR)
    model = v1.Classifier(old["model"], len(labels)).to(device)
    # Start from the first model: same encoder, and the head rows of the labels both models share.
    state = torch.load(V1_DIR / "weights.pt", map_location=device)
    head_w, head_b = state.pop("head.weight"), state.pop("head.bias")
    model.load_state_dict(state, strict=False)
    with torch.no_grad():
        for i, label in enumerate(labels):
            if label in old["labelNames"]:
                j = old["labelNames"].index(label)
                model.head.weight[i], model.head.bias[i] = head_w[j], head_b[j]

    positives = y.sum(0).clip(1)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(np.sqrt((len(y) - positives) / positives), dtype=torch.float32, device=device))
    optimiser = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    per_epoch = (len(texts) + v1.BATCH - 1) // v1.BATCH
    steps = args.epochs * per_epoch
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda s: min(1.0, s / (0.06 * steps)) * max(0.0, (steps - s) / steps))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    V2_DIR.mkdir(parents=True, exist_ok=True)
    checkpoint, done = V2_DIR / "checkpoint.pt", 0
    if checkpoint.exists() and not args.fresh:
        saved = torch.load(checkpoint, map_location=device)
        if saved["labels"] == labels and saved["steps"] == steps:
            model.load_state_dict(saved["weights"])
            optimiser.load_state_dict(saved["optimiser"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            done = saved["done"]
            print(f"resumed from checkpoint at step {done}/{steps}", flush=True)
    for epoch in range(done // per_epoch, args.epochs):
        model.train()
        order = np.random.RandomState(v1.SEED + epoch).permutation(len(texts))
        for start in range(max(0, done - epoch * per_epoch) * v1.BATCH, len(order), v1.BATCH):
            index = order[start:start + v1.BATCH]
            batch = v1.encode(tokenizer, [texts[i] for i in index], device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch)
            loss = loss_fn(logits.float(), torch.tensor(y[index], device=device))
            optimiser.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimiser)
            scaler.update()
            scheduler.step()
            done += 1
            if done % 200 == 0:
                print(f"epoch {epoch + 1}/{args.epochs} step {done}/{steps} loss {loss.item():.4f}", flush=True)
            if done % v1.CHECKPOINT_EVERY == 0:
                temporary = checkpoint.with_suffix(".tmp")
                torch.save({"labels": labels, "steps": steps, "done": done, "weights": model.state_dict(),
                            "optimiser": optimiser.state_dict(), "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict()}, temporary)
                temporary.replace(checkpoint)
    torch.save(model.state_dict(), V2_DIR / "weights.pt")
    tokenizer.save_pretrained(V2_DIR)
    (V2_DIR / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    (V2_DIR / "base.json").write_text(json.dumps(old["model"]), encoding="utf-8")
    (V2_DIR / "config.json").unlink(missing_ok=True)  # written by evaluate, for these weights
    V2_SCORES.unlink(missing_ok=True)  # scores cached from earlier weights
    print("training finished", flush=True)


def evaluate(_args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_audit()
    train_data = training_rows(rows)
    labels = label_names(train_data)
    names1, scores1 = cached_scores(V1_SCORES, V1_DIR, rows, device)
    names2, scores2 = cached_scores(V2_SCORES, V2_DIR, rows, device)
    tfidf = tfidf_scores(train_data, labels, [r["text"] for r in rows])
    mixed = (scores2[:, [names2.index(l) for l in labels]] + tfidf) / 2
    old = json.loads((V1_DIR / "config.json").read_text(encoding="utf-8"))
    as_shipped = {l: (old["thresholds"][l] if old["labels"][l]["written"] else audit.CANDIDATE_MIN if l in ("SARA", "TUDUHAN") else None) for l in names1}
    variants = {"v1-as-is": (names1, scores1), "v1-recal": (names1, scores1), "tfidf": (labels, tfidf),
                "v2": (names2, scores2), "v2+tfidf": (labels, mixed)}
    print("corpus-weighted precision / recall on audit-test (correct rows / rows the model tagged):")
    report = compare(rows, labels, variants, fixed={"v1-as-is": as_shipped})

    # The split above shows how unstable a threshold picked on ~1,000 rows is: one random-stratum row stands for
    # thousands of corpus rows. So the shipped rule is one variant for every label (encoder + TF-IDF averaged),
    # with its threshold walked down on all held-out rows against a stricter floor, and an interval on each number.
    weight = corpus_weights(rows)
    held = np.array([r["part"] != "train" for r in rows])
    groups = np.array([f"{r['platform']}/{r['stratum']}" for r in rows])
    platform = np.array([r["platform"] for r in rows])
    rules = {}
    print(f"\nshipped rule = {SHIPPED} at precision floor {SHIP_PRECISION}, on {int(held.sum())} held-out rows "
          "(precision and recall with 10th-90th percentile bootstrap interval):")
    for label in labels:
        truth = np.array([label in r["labels"] for r in rows])
        score = mixed[:, labels.index(label)]
        threshold = THRESHOLD_OVERRIDE.get(label) or calibrate(truth[held], score[held], weight[held], SHIP_PRECISION)
        before = as_shipped.get(label)
        old_result = weighted(truth[held], (scores1[:, names1.index(label)] >= before)[held], weight[held]) if before is not None else None
        old_text = f"first model P={old_result['precision']} R={old_result['recall']}" if old_result else "first model: not written"
        if threshold is None:
            rules[label] = {"variant": None, "firstModel": old_result}
            print(f"  {label:18s} not written (no threshold holds {SHIP_PRECISION}) | {old_text}")
            continue
        predicted = score >= threshold
        result = weighted(truth[held], predicted[held], weight[held])
        low_high = interval(truth[held], predicted[held], weight[held], groups[held])
        by_platform = {}
        for name in audit.PLATFORMS:
            mask = held & (platform == name)
            by_platform[name] = weighted(truth[mask], predicted[mask], weight[mask])
        rules[label] = {"variant": SHIPPED, "threshold": threshold, "held": result, "interval": low_high,
                        "byPlatform": by_platform, "firstModel": old_result}
        print(f"  {label:18s} t={threshold:.2f} P={result['precision']:.2f} {low_high['precision']} R={result['recall']:.2f} {low_high['recall']} "
              f"({result['correctRows']}/{result['predictedRows']}) | {old_text}")
        print("  " + " " * 18 + " " + "  ".join(f"{name}: P={v['precision']} ({v['correctRows']}/{v['predictedRows']})" for name, v in by_platform.items()))
    config = {"model": json.loads((V2_DIR / "base.json").read_text(encoding="utf-8")), "labelNames": names2, "rules": rules,
              "templatMinCopies": TEMPLAT_MIN_COPIES, "trainedOn": "labelled sample (train + validation) + audit-train x3"}
    (V2_DIR / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    REPORT.write_text(json.dumps({"stage": "evaluate", "labels": report, "rules": rules}, indent=2), encoding="utf-8")


def messages(platforms=None):
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as source:
        for line in source:
            message = json.loads(line)
            if platforms is None or message["platform"] in platforms:
                yield message


def write_scores(path, platforms, chunk, score_chunk):
    """One line per message, in messages.jsonl order: {"id", "s": [score per label]}. compose relies on that order."""
    done = 0
    with path.open("w", encoding="utf-8") as out:
        ids, texts = [], []

        def flush():
            nonlocal done
            if not ids:
                return
            for message_id, row in zip(ids, score_chunk(texts)):
                out.write(json.dumps({"id": message_id, "s": [round(float(s), 3) for s in row]}) + "\n")
            done += len(ids)
            ids.clear()
            texts.clear()
            print(f"  scored {done:,}", file=sys.stderr, flush=True)

        for message in messages(platforms):
            ids.append(message["id"])
            texts.append(silver.normalise(message["text"]))
            if len(ids) >= chunk:
                flush()
        flush()
    print(f"{done:,} rows -> {path}")


def score_encoder(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    names = json.loads((V2_DIR / "labels.json").read_text(encoding="utf-8"))
    model = v1.Classifier(json.loads((V2_DIR / "base.json").read_text(encoding="utf-8")), len(names)).to(device)
    model.load_state_dict(torch.load(V2_DIR / "weights.pt", map_location=device))
    tokenizer = AutoTokenizer.from_pretrained(V2_DIR)
    platforms = set(args.platforms.split(","))
    write_scores(ENCODER_SCORES, platforms, 20_000, lambda texts: v1.predict(model, tokenizer, texts, device, batch_size=128))


def score_tfidf(_args):
    train_data = training_rows(load_audit())
    labels = label_names(train_data)
    transform = silver.vectorise([t for t, _ in train_data])
    x_train = transform([t for t, _ in train_data])
    models = [LogisticRegression(C=8.0, class_weight="balanced", max_iter=2000).fit(x_train, np.array([l in ls for _, ls in train_data]))
              for l in labels]
    SCORE_LABELS.write_text(json.dumps(labels), encoding="utf-8")

    def score_chunk(texts):
        x = transform(texts)
        return np.stack([m.predict_proba(x)[:, 1] for m in models], axis=1)

    write_scores(TFIDF_SCORES, None, silver.CHUNK, score_chunk)


def kaggle_scores(prefix=""):
    """Encoder scores come back from Kaggle as part files per text dataset (youtube-text-part-NNN.jsonl,
    other-text-part-NNN.jsonl), in the order export_for_kaggle wrote them."""
    for path in sorted(KAGGLE_SCORES.glob(f"{prefix}part-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                yield json.loads(line)


def compose(_args):
    """Final labels: mean of encoder and TF-IDF score against each label's threshold, TEMPLAT from copy count."""
    config = json.loads((V2_DIR / "config.json").read_text(encoding="utf-8"))
    names = config["labelNames"]
    tfidf_names = json.loads(SCORE_LABELS.read_text(encoding="utf-8"))
    rules = [(l, names.index(l), tfidf_names.index(l), r["threshold"]) for l, r in config["rules"].items() if r.get("variant")]
    youtube_stream = kaggle_scores("youtube-text-") if any(KAGGLE_SCORES.glob("youtube-text-part-*.jsonl")) else kaggle_scores()
    other_stream = (json.loads(line) for line in ENCODER_SCORES.open(encoding="utf-8")) if ENCODER_SCORES.exists() else kaggle_scores("other-text-")
    totals, written, skipped = Counter(), 0, Counter()
    with TFIDF_SCORES.open(encoding="utf-8") as tfidf_stream, LABELS_OUT.open("w", encoding="utf-8") as out:
        for message in messages():
            sparse = json.loads(tfidf_stream.readline())
            dense = next(youtube_stream if message["platform"].startswith("youtube") else other_stream, None)
            if sparse["id"] != message["id"]:
                sys.exit(f"TF-IDF scores are out of step at {message['id']}: score the corpus again after a rebuild")
            if dense is None or dense.get("id", dense.get("message_id")) != message["id"]:
                skipped[message["platform"]] += 1  # no encoder score for this row (yet): leave it unlabelled
                if dense is not None:
                    sys.exit(f"encoder scores are out of step at {message['id']}")
                continue
            hit = {label: round((dense["s"][i] + sparse["s"][j]) / 2, 3) for label, i, j, t in rules if (dense["s"][i] + sparse["s"][j]) / 2 >= t}
            found = sorted(hit, key=hit.get, reverse=True)
            if (message.get("cluster_size") or 1) >= config["templatMinCopies"]:
                found.append("TEMPLAT")
            found = found or ["NONE"]
            totals.update(f"{message['platform']}:{l}" for l in found)
            record = {"message_id": message["id"], "labels": found, "label_source": LABEL_SOURCE}
            if hit:
                record["scores"] = hit
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
    print(f"{written:,} rows labelled -> {LABELS_OUT}; without encoder scores: {dict(skipped)}")
    for key, count in sorted(totals.items()):
        print(f"  {key:28s} {count:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = {"prepare": prepare, "train": train, "evaluate": evaluate, "score-encoder": score_encoder,
                "score-tfidf": score_tfidf, "compose": compose}
    parser.add_argument("command", choices=list(commands))
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--platforms", default="x,threads,tiktok", help="score-encoder: platforms scored on this machine")
    arguments = parser.parse_args()
    commands[arguments.command](arguments)
