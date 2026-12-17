#!/usr/bin/env python3
"""Apply a filled-in SARA review sheet (from export_sara_review.py) to the human labels of the web app.

  python apply_sara_review.py PATH/sara-cek-ulang.xlsx [--annotator teman] [--dry-run]

Only rows with cek_SARA filled are used:
  SARA   the label keeps SARA (added if missing) + label_lain_yang_benar
  BUKAN  SARA is removed; label_lain_yang_benar is added; nothing left -> NONE
  RAGU   SARA is removed and UNCERTAIN is added (the training export drops UNCERTAIN rows), reviewer's note kept
Rows without a human label yet get one built the same way from the AI label.

Safety: data/labels/human.sqlite is copied to data/labels/backup/human-<time>.sqlite first (SQLite backup API, safe while the
web app runs); the reviewer's verdicts are also kept as data/labels/sara-review-<annotator>.csv; every changed row gets
"[cek SARA <annotator>: <verdict>] <note>" appended to its note, so the change can be traced and undone.
"""

import argparse
import csv
from collections import Counter
from datetime import datetime, timezone
import sqlite3

import train_silver as silver

ROOT = silver.PROJECT_ROOT
HUMAN = ROOT / "data/labels/human.sqlite"
ORDER = ["JUDOL_PROMO", "JUDOL_DISKUSI", "JUDOL_PARTISIPASI", "SARA", "TOXIC", "KEKERASAN", "HUKUMAN_MATI", "SCAM", "PORNO_SPAM",
         "TUDUHAN", "TEMPLAT", "IKLAN", "NONE", "UNCERTAIN"]


def split_labels(value):
    return {x.strip().upper() for x in str(value or "").replace(",", "|").split("|") if x.strip() and x.strip().lower() != "none"} \
        if str(value or "").strip().lower() not in ("", "none") else set()


def ordered(labels):
    if len(labels) > 1:
        labels = labels - {"NONE"}
    return "|".join(sorted(labels, key=lambda x: ORDER.index(x) if x in ORDER else 99))


def read_sheet(path):
    from openpyxl import load_workbook

    book = load_workbook(path, read_only=True, data_only=True)
    rows = list(book["cek ulang"].iter_rows(values_only=True))
    header = list(rows[0])
    return [dict(zip(header, r)) for r in rows[1:]]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sheet")
    parser.add_argument("--annotator", default="teman")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    filled = []
    for row in read_sheet(args.sheet):
        verdict = str(row.get("cek_SARA") or "").strip().upper()
        if verdict:
            if verdict not in ("SARA", "BUKAN", "RAGU"):
                raise SystemExit(f"nilai cek_SARA tidak dikenal di baris {row.get('no')}: {verdict!r}")
            row["cek_SARA"] = verdict
            filled.append(row)
    print(f"{len(filled):,} baris terisi: {dict(Counter(r['cek_SARA'] for r in filled))}")

    connection = sqlite3.connect(HUMAN, timeout=10)
    connection.execute("PRAGMA busy_timeout = 10000")
    current = {m: (l, c, n) for m, l, c, n in connection.execute("SELECT message_id, labels, confidence, note FROM human_labels")}

    changes, summary = [], Counter()
    for row in filled:
        m, verdict = row["message_id"], row["cek_SARA"]
        other = split_labels(row.get("label_lain_yang_benar")) - {"SARA"}
        note_text = str(row.get("catatan_cek") or "").strip()
        if m in current:
            before, confidence, note = current[m]
            base = set(before.split("|"))
        else:
            before, confidence, note = None, "medium", ""
            base = split_labels(row.get("label_ai"))
        rest = base - {"SARA", "UNCERTAIN", "NONE"}
        if verdict == "SARA":
            after = rest | other | {"SARA"}
        elif verdict == "BUKAN":
            after = (rest | other) or {"NONE"}
        else:
            after = rest | other | {"UNCERTAIN"}
        after_text = ordered(after)
        tag = f"[cek SARA {args.annotator}: {verdict}]" + (f" {note_text}" if note_text else "")
        summary[(verdict, "berubah" if after_text != before else "sama")] += 1
        if after_text != before or tag not in (note or ""):
            new_note = ((note or "").strip() + " " + tag).strip()
            new_confidence = "medium" if verdict == "RAGU" else confidence
            changes.append((m, after_text, new_confidence, new_note, before))

    print("ringkasan:", {f"{v} {s}": n for (v, s), n in sorted(summary.items())})
    print("contoh perubahan:")
    for m, after, _, _, before in [c for c in changes if c[1] != c[4]][:8]:
        print(f"  {before} -> {after}")
    if args.dry_run:
        print("dry run: tidak ada yang ditulis")
        return

    backup_dir = HUMAN.parent / "backup"
    backup_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = sqlite3.connect(backup_dir / f"human-{stamp}.sqlite")
    connection.backup(backup)
    backup.close()

    review_file = HUMAN.parent / f"sara-review-{args.annotator}.csv"
    with open(review_file, "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["message_id", "kelompok", "label_sebelum", "cek_SARA", "label_lain_yang_benar", "catatan_cek"])
        for row in filled:
            writer.writerow([row["message_id"], row.get("kelompok"), current.get(row["message_id"], ("",))[0], row["cek_SARA"],
                             row.get("label_lain_yang_benar") or "", row.get("catatan_cek") or ""])

    now = datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    with connection:
        for m, after, confidence, note, before in changes:
            if before is None:
                connection.execute("INSERT INTO human_labels (message_id, labels, confidence, note, labeled_at) VALUES (?, ?, ?, ?, ?)",
                                   (m, after, confidence, note, now))
            else:
                connection.execute("UPDATE human_labels SET labels = ?, confidence = ?, note = ? WHERE message_id = ?",
                                   (after, confidence, note, m))
    connection.close()
    print(f"{len(changes):,} baris ditulis | backup: {backup_dir / f'human-{stamp}.sqlite'} | penilaian {args.annotator}: {review_file}")


if __name__ == "__main__":
    main()
