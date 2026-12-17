#!/usr/bin/env python3
"""Merge the account verdicts of the annotators (web app, /buzzer/export) into one label file.

  python merge_buzzer_labels.py

Reads  data/labels/buzzer-labels-*.csv     one file per annotator: authorKey, annotator, part, assignment, buzzer_label, buzzer_type, notes
Writes data/corpus/audit/buzzer-labels.csv           authorKey, buzzer_label, buzzer_type, annotators, agreed, evidence
                                                      (read by build_final_datasets.py and train_buzzer.py)
       data/corpus/audit/buzzer-disagreements.csv    accounts both judged with different verdicts, to talk through
and prints how often the annotators agree on the shared accounts (raw agreement and Cohen's kappa).

Rule for the final label: one verdict -> that verdict; two equal verdicts -> that verdict; two different verdicts -> "ragu".
"buang" (foreign language, crypto) stays in the file so the reason is not lost; drop those rows when training.
`evidence` (kinds of evidence ticked for a buzzer verdict: teks, waktu, akun, jaringan, target) is the union over the annotators
who agreed; exports made before the column existed simply leave it empty.
"""

import csv
from collections import Counter, defaultdict

import train_silver as silver

LABELS_DIR = silver.PROJECT_ROOT / "data/labels"
AUDIT = silver.CORPUS / "audit"
VERDICTS = ("judol", "buzzer", "normal", "buang", "ragu")


def kappa(pairs):
    """Cohen's kappa for two raters over the same items."""
    total = len(pairs)
    if not total:
        return None
    observed = sum(a == b for a, b in pairs) / total
    first, second = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(first[v] * second[v] for v in VERDICTS) / total ** 2
    return None if expected == 1 else (observed - expected) / (1 - expected)


def main():
    files = sorted(LABELS_DIR.glob("buzzer-labels-*.csv"))
    if not files:
        raise SystemExit(f"no buzzer-labels-*.csv in {LABELS_DIR}: download them from /buzzer/export in the web app")
    verdicts = defaultdict(dict)  # authorKey -> annotator -> row (the newest row per annotator wins)
    for path in files:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                if row["buzzer_label"] not in VERDICTS:
                    print(f"skipped unknown verdict {row['buzzer_label']!r} in {path.name}")
                    continue
                current = verdicts[row["authorKey"]].get(row["annotator"])
                if current is None or row["labeled_at"] >= current["labeled_at"]:
                    verdicts[row["authorKey"]][row["annotator"]] = row
    annotators = sorted({name for by in verdicts.values() for name in by})
    print(f"{len(files)} file(s), annotators: {annotators}, accounts judged: {len(verdicts):,}")
    for name in annotators:
        mine = [by[name]["buzzer_label"] for by in verdicts.values() if name in by]
        print(f"  {name}: {len(mine):,} accounts  {dict(Counter(mine).most_common())}")

    AUDIT.mkdir(parents=True, exist_ok=True)
    both, disagreements, final = [], [], Counter()
    with (AUDIT / "buzzer-labels.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["authorKey", "buzzer_label", "buzzer_type", "annotators", "agreed", "evidence"])
        for key, by in sorted(verdicts.items()):
            rows = [by[name] for name in sorted(by)]
            labels = [r["buzzer_label"] for r in rows]
            if len(rows) >= 2:
                both.append((labels[0], labels[1]))
            agreed = len(set(labels)) == 1
            label = labels[0] if agreed else "ragu"
            reason = rows[0]["buzzer_type"] if agreed else ""
            if len(rows) >= 2 and not agreed:
                disagreements.append((key, rows))
            evidence = sorted({kind for r in rows for kind in (r.get("evidence") or "").split("|") if kind}) if agreed else []
            writer.writerow([key, label, reason, "|".join(r["annotator"] for r in rows), "" if len(rows) < 2 else int(agreed), "|".join(evidence)])
            final[label] += 1
    with (AUDIT / "buzzer-disagreements.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["authorKey", "annotator_1", "label_1", "notes_1", "annotator_2", "label_2", "notes_2"])
        for key, rows in disagreements:
            writer.writerow([key, rows[0]["annotator"], rows[0]["buzzer_label"], rows[0]["notes"], rows[1]["annotator"], rows[1]["buzzer_label"], rows[1]["notes"]])

    print(f"final labels: {dict(final.most_common())} -> {AUDIT / 'buzzer-labels.csv'}")
    if both:
        same = sum(a == b for a, b in both)
        value = kappa(both)
        print(f"judged by two people: {len(both)} accounts; same verdict: {same} ({same / len(both):.0%}); "
              f"Cohen's kappa: {'-' if value is None else f'{value:.2f}'}")
        print("  kappa below about 0.6 means the guide is read differently: talk through buzzer-disagreements.csv before trusting the labels")
        confusion = Counter(both)
        for (a, b), count in confusion.most_common(8):
            if a != b:
                print(f"  {a} vs {b}: {count}")
    else:
        print("no account was judged by two people yet, so agreement cannot be measured")


if __name__ == "__main__":
    main()
