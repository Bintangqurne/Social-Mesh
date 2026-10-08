#!/usr/bin/env python3
"""Package the JUDOL_PROMO texts for sharing (data/export/judol-promo/).

  python export_judol_promo.py

Two files, never mixed:
  judol-promo-judged.jsonl   rows judged one by one (labels-ai.jsonl + audit sets), label_source "judged"
  judol-promo-model.jsonl    model labels (labels-v3, score >= 0.90), label_source "model-v3"
Each row: id (hash, not the platform id), platform, text (@mentions masked, exact duplicates merged), copies, labels,
score (model file only). No author key, time, video or platform message id.
"""

import hashlib
import json
import re

import audit_encoder as audit
import train_silver as silver

CORPUS = silver.CORPUS
OUT = silver.PROJECT_ROOT / "data/export/judol-promo"
MENTION = re.compile(r"@[\w.]+")
KEEP = {"JUDOL_PROMO", "TEMPLAT", "SCAM", "TOXIC", "SARA", "KEKERASAN", "PORNO_SPAM"}


def shown(labels):
    return sorted(l for l in labels if l in KEEP)


def key(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def main():
    judged, model = {}, {}
    for path in (CORPUS / "labels-ai.jsonl", *sorted(audit.AUDIT.glob("*-labels.jsonl"))):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                judged[record["message_id"]] = record["labels"]
    judged = {i: l for i, l in judged.items() if "JUDOL_PROMO" in l}
    with (CORPUS / "labels-v3.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if "JUDOL_PROMO" in record["labels"] and record.get("scores", {}).get("JUDOL_PROMO", 0) >= 0.90:
                model[record["message_id"]] = record

    wanted = set(judged) | set(model)
    texts = {}
    with (CORPUS / "messages.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if audit.message_id_of(line) in wanted:
                message = json.loads(line)
                texts[message["id"]] = (message["platform"], MENTION.sub("@user", (message["text"] or "").strip()))

    OUT.mkdir(parents=True, exist_ok=True)
    for name, source, source_name in (("judol-promo-judged.jsonl", judged, "judged"), ("judol-promo-model.jsonl", model, "model-v3")):
        groups = {}
        for message_id in source:
            if message_id not in texts:
                continue
            platform, text = texts[message_id]
            if not text:
                continue
            group = groups.setdefault((platform, key(text)), {"text": text, "ids": [], "labels": set(), "score": 0.0})
            group["ids"].append(message_id)
            labels = source[message_id]["labels"] if isinstance(source[message_id], dict) else source[message_id]
            group["labels"].update(shown(labels))
            if isinstance(source[message_id], dict):
                group["score"] = max(group["score"], source[message_id]["scores"]["JUDOL_PROMO"])
        with (OUT / name).open("w", encoding="utf-8") as out:
            for (platform, _), group in sorted(groups.items()):
                row = {"id": hashlib.sha256(group["ids"][0].encode()).hexdigest()[:12], "platform": platform, "text": group["text"],
                       "copies": len(group["ids"]), "labels": sorted(group["labels"]), "label_source": source_name}
                if source_name != "judged":
                    row["score"] = group["score"]
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
        per_platform = {}
        for platform, _ in groups:
            per_platform[platform] = per_platform.get(platform, 0) + 1
        print(f"{name}: {len(groups)} distinct texts from {sum(len(g['ids']) for g in groups.values())} rows  {per_platform}")


if __name__ == "__main__":
    main()
