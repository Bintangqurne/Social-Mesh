#!/usr/bin/env python3
"""Label the messages that labels-v3.jsonl does not cover yet (rows added by a corpus rebuild), with the v3 transformer on Kaggle.

  python label_new.py export     rows missing from labels-v3.jsonl -> data/kaggle/new-text/part-00N.jsonl  (+ ids list)
  python label_new.py tfidf      TF-IDF scores for those rows -> data/corpus/scores-v3-new-tfidf.jsonl
  python label_new.py compose    Kaggle scores + TF-IDF + copy count -> labels-v3-new.jsonl and labels-v3-full.jsonl

Kaggle step between export and compose (kaggle/README.md has the details):
  upload data/kaggle/new-text/ as a private dataset "new-text"; open the notebook with ONLY encoder-model-v3 and new-text attached;
  run it; download labels-encoder-youtube.zip and unpack it into data/corpus/scores-v3-new/  (files: new-text-part-00N.jsonl)

Rows are matched by id, so it does not matter that a rebuild changed the order of messages.jsonl. labels-v3.jsonl is never edited:
labels-v3-full.jsonl is written fresh in the current corpus order (old + new rows, TEMPLAT from the current copy counts).
"""

import argparse
import json
import re
import shutil
import sys

import train_encoder_v2 as v2
import train_encoder_v3 as v3
import train_silver as silver

CORPUS = silver.CORPUS
KAGGLE_OUT = silver.PROJECT_ROOT / "data/kaggle/new-text"
NEW_IDS = CORPUS / "labels-v3-new-ids.txt"
NEW_TFIDF = CORPUS / "scores-v3-new-tfidf.jsonl"
NEW_KAGGLE = CORPUS / "scores-v3-new"
LABELS_OLD, LABELS_NEW, LABELS_FULL = CORPUS / "labels-v3.jsonl", CORPUS / "labels-v3-new.jsonl", CORPUS / "labels-v3-full.jsonl"
MENTION = re.compile(r"@[\w.]+")
PART_SIZE = 70_000  # two parts for ~135k rows: one per Kaggle GPU
ID_START = len('{"message_id": "')


def known_ids():
    ids = set()
    with LABELS_OLD.open(encoding="utf-8") as stream:
        for line in stream:
            ids.add(line[ID_START:line.index('"', ID_START)])
    return ids


def missing_messages():
    known = known_ids()
    for message in v2.messages():
        if message["id"] not in known and (message.get("text") or "").strip():
            yield message


def export(_args):
    if KAGGLE_OUT.exists():
        shutil.rmtree(KAGGLE_OUT)
    KAGGLE_OUT.mkdir(parents=True)
    count, by_platform, out = 0, {}, None
    with NEW_IDS.open("w", encoding="utf-8") as ids:
        for message in missing_messages():
            if count % PART_SIZE == 0:
                if out:
                    out.close()
                out = (KAGGLE_OUT / f"part-{count // PART_SIZE:03d}.jsonl").open("w", encoding="utf-8")
            text = silver.normalise(MENTION.sub("@user", message["text"] or ""))
            out.write(json.dumps({"id": message["id"], "text": text}, ensure_ascii=False) + "\n")
            ids.write(message["id"] + "\n")
            count += 1
            by_platform[message["platform"]] = by_platform.get(message["platform"], 0) + 1
    if out:
        out.close()
    print(f"{count:,} messages without labels -> {KAGGLE_OUT}  {by_platform}")


def tfidf(_args):
    wanted = set(NEW_IDS.read_text(encoding="utf-8").split())
    old, clean = v3.training_rows(v2.load_audit())
    labels = v3.label_names(old, clean)
    transform, models = v3.tfidf_models(old, clean, labels)
    (CORPUS / "scores-v3-labels.json").write_text(json.dumps(labels), encoding="utf-8")
    ids, texts, done = [], [], 0
    with NEW_TFIDF.open("w", encoding="utf-8") as out:
        def flush():
            nonlocal done
            for message_id, row in zip(ids, v3.tfidf_score(transform, models, texts)):
                out.write(json.dumps({"id": message_id, "s": [round(float(s), 3) for s in row]}) + "\n")
            done += len(ids)
            ids.clear()
            texts.clear()

        for message in v2.messages():
            if message["id"] in wanted:
                ids.append(message["id"])
                texts.append(silver.normalise(message["text"]))
                if len(ids) >= silver.CHUNK:
                    flush()
        if ids:
            flush()
    print(f"{done:,} rows -> {NEW_TFIDF}")


def read_scores(paths):
    scores = {}
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                scores[row["id"]] = row["s"]
    return scores


def read_label_scores(path):
    """message_id -> the scores of the labels that passed (None when the row had none)."""
    found = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            found[record["message_id"]] = record.get("scores")
    return found


def compose(_args):
    config = json.loads((v3.V3_DIR / "config.json").read_text(encoding="utf-8"))
    names = config["labelNames"]
    tfidf_names = json.loads((CORPUS / "scores-v3-labels.json").read_text(encoding="utf-8"))
    rules = [(label, names.index(label), tfidf_names.index(label), r["threshold"]) for label, r in config["rules"].items() if r.get("variant")]
    copies = config["templatMinCopies"]

    encoder = read_scores(sorted(NEW_KAGGLE.glob("*part-*.jsonl")))
    sparse = read_scores([NEW_TFIDF])
    if not encoder:
        sys.exit(f"no Kaggle score files in {NEW_KAGGLE}: unpack labels-encoder-youtube.zip there first")
    missing = [i for i in sparse if i not in encoder]
    if missing:
        print(f"WARNING: {len(missing):,} rows have no Kaggle score and stay unlabelled (first: {missing[0]})", file=sys.stderr)

    totals, written = {}, 0
    with LABELS_NEW.open("w", encoding="utf-8") as out:
        for message in v2.messages():
            dense, tfidf_row = encoder.get(message["id"]), sparse.get(message["id"])
            if dense is None or tfidf_row is None:
                continue
            hit = {label: round((dense[i] + tfidf_row[j]) / 2, 3) for label, i, j, t in rules if (dense[i] + tfidf_row[j]) / 2 >= t}
            found = sorted(hit, key=hit.get, reverse=True)
            if (message.get("cluster_size") or 1) >= copies:
                found.append("TEMPLAT")
            found = found or ["NONE"]
            record = {"message_id": message["id"], "labels": found, "label_source": "model-v3"}
            if hit:
                record["scores"] = hit
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            written += 1
            for label in found:
                key = f"{message['platform']}:{label}"
                totals[key] = totals.get(key, 0) + 1
    print(f"{written:,} new rows labelled -> {LABELS_NEW}")
    for key, count in sorted(totals.items()):
        print(f"  {key:28s} {count:,}")

    # The rebuild also changed the copy counts of old rows, so TEMPLAT is taken from the current corpus for every row.
    old, fresh = read_label_scores(LABELS_OLD), read_label_scores(LABELS_NEW)
    full, uncovered = 0, 0
    with LABELS_FULL.open("w", encoding="utf-8") as out:
        for message in v2.messages():
            message_id = message["id"]
            if message_id in old:
                scores = old[message_id]
            elif message_id in fresh:
                scores = fresh[message_id]
            else:
                uncovered += 1
                continue
            found = sorted(scores, key=scores.get, reverse=True) if scores else []
            if (message.get("cluster_size") or 1) >= copies:
                found.append("TEMPLAT")
            record = {"message_id": message_id, "labels": found or ["NONE"], "label_source": "model-v3"}
            if scores:
                record["scores"] = scores
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            full += 1
    print(f"{full:,} rows -> {LABELS_FULL} (current corpus order, TEMPLAT from current copy counts); rows without a label: {uncovered:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["export", "tfidf", "compose"])
    arguments = parser.parse_args()
    {"export": export, "tfidf": tfidf, "compose": compose}[arguments.command](arguments)
