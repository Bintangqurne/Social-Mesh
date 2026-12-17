#!/usr/bin/env python3
"""Export SARA messages for a manual re-check (data/export/sara-review/).

  python export_sara_review.py [--model-sample 300]

Reads  data/corpus/corpus.sqlite        text, platform, parent message, cluster, AI labels (labels_ai)
       data/labels/human.sqlite         labels set in the web app
       data/corpus/labels-v3-full.jsonl model v3 labels and SARA score
Writes data/export/sara-review/
  sara-cek-ulang.xlsx   one sheet to fill in (dropdown cek_SARA), plus "panduan" and "ringkasan" sheets
  sara-cek-ulang.csv    the same rows (UTF-8 with BOM, opens in Excel)
  README.md

Groups (column `kelompok`, also the sort order):
  1-manusia-SARA          you labelled it SARA in the web app
  2-beda-pendapat         human, AI and model v3 disagree about SARA
  3-ai-SARA-belum-dicek   AI-assisted label says SARA, no human has looked; lowest model score first (most doubtful)
  4-model-SARA-sampel     model v3 says SARA, nobody judged it; stratified sample over score bins
Text stays local: the files contain other people's comments and must not be shared outside the team.
"""

import argparse
from collections import Counter
import csv
import json
import random
import re
import sqlite3

import train_silver as silver

ROOT = silver.PROJECT_ROOT
CORPUS = ROOT / "data/corpus/corpus.sqlite"
HUMAN = ROOT / "data/labels/human.sqlite"
V3 = ROOT / "data/corpus/labels-v3-full.jsonl"
OUT = ROOT / "data/export/sara-review"

# Words that often appear in SARA messages. Only a reading aid (column kata_pemicu): they are NOT a label.
TRIGGERS = ["indon", "malaydesh", "malingsia", "aseng", "asing", "cina", "china", "cokin", "chindo", "kafir", "kapir", "monyet", "yaman",
            "arab", "onta", "unta", "yahudi", "zionis", "kristen", "katolik", "islam", "muslim", "hindu", "budha", "buddha", "kristenisasi",
            "islamisasi", "papua", "jawa", "batak", "madura", "sunda", "bugis", "ambon", "dayak", "pribumi", "nonpribumi", "negro",
            "babi", "anjing", "usir", "ganyang", "mualaf", "murtad", "syiah", "wahabi", "ahmadiyah", "lgbt", "homo", "bencong"]
TRIGGER = re.compile(r"\b(" + "|".join(TRIGGERS) + r")\w*", re.I)
COLUMNS = ["no", "kelompok", "alasan", "message_id", "platform", "source_type", "created_at", "text", "konteks_induk", "like_count",
           "cluster_size", "cluster_authors", "label_manusia", "label_ai", "ai_keyakinan", "ai_catatan", "label_model_v3",
           "skor_model_v3_SARA", "kata_pemicu", "cek_SARA", "label_lain_yang_benar", "catatan_cek"]
FILL = {"cek_SARA", "label_lain_yang_benar", "catatan_cek"}
DEFINITION = ("SARA: merendahkan orang KARENA suku, agama, ras, asal negara atau daerah, atau orientasinya: julukan penghinaan untuk "
              "kelompok (malaydesh, indon, aseng, kafir sebagai makian, monyet untuk orang Papua, yaman sebagai ejekan asal-usul), "
              "generalisasi negatif (orang X itu penipu), ajakan mengusir atau melarang kelompok. BUKAN SARA: membahas agama atau suku "
              "tanpa merendahkan, kritik pada tokoh atau ormas agama, perdebatan ajaran, kritik pada negara atau pemerintah asing tanpa "
              "menyerang bangsanya. Julukan politik (kadrun, cebong, termul, zionis) masuk TOXIC.")


def read_v3():
    """SARA score from model v3 (only rows it labelled SARA carry a score) and the label list of every SARA row."""
    scores, v3_labels = {}, {}
    with open(V3, encoding="utf-8") as stream:
        for line in stream:
            if '"SARA"' not in line:
                continue
            record = json.loads(line)
            if "SARA" in record.get("labels", []):
                scores[record["message_id"]] = record.get("scores", {}).get("SARA")
                v3_labels[record["message_id"]] = "|".join(record["labels"])
    return scores, v3_labels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-sample", type=int, default=300)
    parser.add_argument("--seed", type=int, default=20261122)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    corpus = sqlite3.connect(f"file:{CORPUS.as_posix()}?mode=ro", uri=True)
    human = {}
    if HUMAN.exists():
        connection = sqlite3.connect(f"file:{HUMAN.as_posix()}?mode=ro", uri=True)
        human = {m: l for m, l in connection.execute("SELECT message_id, labels FROM human_labels")}
        connection.close()
    ai = {m: (l, c, n) for m, l, c, n in corpus.execute("SELECT message_id, labels, confidence, note FROM labels_ai")}
    print(f"human {len(human):,} | ai {len(ai):,} | reading model v3 ...", flush=True)
    v3_score, v3_labels = read_v3()
    print(f"model v3 SARA: {len(v3_score):,}", flush=True)

    def has_sara(labels):
        return labels is not None and "SARA" in labels.split("|")

    chosen = {}  # message_id -> (group, reason)
    for m, labels in human.items():
        if has_sara(labels):
            reason = "AI juga SARA" if has_sara(ai.get(m, (None,))[0]) else "AI tidak memberi SARA"
            chosen[m] = ("1-manusia-SARA", reason)
    for m in set(human) | set(ai):
        if m in chosen:
            continue
        h, a, v = human.get(m), ai.get(m, (None,))[0], m in v3_score
        if h is not None and not has_sara(h) and (has_sara(a) or v):
            chosen[m] = ("2-beda-pendapat", "kamu: bukan SARA, " + ("AI: SARA" if has_sara(a) else "model v3: SARA"))
        elif h is None and has_sara(a) and not v:
            chosen[m] = ("2-beda-pendapat", "AI: SARA, model v3: bukan")
        elif h is None and a is not None and not has_sara(a) and v and (v3_score[m] or 0) >= 0.8:
            chosen[m] = ("2-beda-pendapat", "AI: bukan SARA, model v3: SARA yakin (>= 0,8)")
    for m, (labels, _, _) in ai.items():
        if m not in chosen and m not in human and has_sara(labels):
            chosen[m] = ("3-ai-SARA-belum-dicek", "belum dicek manusia")

    rng = random.Random(args.seed)
    unjudged = [m for m in v3_score if m not in human and m not in ai]
    bins = [(0.0, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 0.9), (0.9, 1.01)]
    per_bin = max(1, args.model_sample // len(bins))
    for low, high in bins:
        pool = [m for m in unjudged if low <= (v3_score[m] or 0) < high]
        for m in rng.sample(pool, min(per_bin, len(pool))):
            chosen[m] = ("4-model-SARA-sampel", f"skor {low:.1f}-{min(high, 1):.1f}, belum dinilai siapa pun")

    ids = list(chosen)
    messages = {}
    for start in range(0, len(ids), 900):
        chunk = ids[start:start + 900]
        query = (f"SELECT id, platform, source_type, created_at, text, parent_id, like_count, cluster_size, cluster_authors "
                 f"FROM messages WHERE id IN ({','.join('?' * len(chunk))})")
        for row in corpus.execute(query, chunk):
            messages[row[0]] = row
    parents = {r[5] for r in messages.values() if r[5]}
    parent_text = {}
    parent_ids = list(parents)
    for start in range(0, len(parent_ids), 900):
        chunk = parent_ids[start:start + 900]
        for pid, text in corpus.execute(f"SELECT id, text FROM messages WHERE id IN ({','.join('?' * len(chunk))})", chunk):
            parent_text[pid] = text
    corpus.close()

    rows = []
    for m, (group, reason) in chosen.items():
        if m not in messages:
            continue
        _, platform, source_type, created_at, text, parent_id, likes, cluster_size, cluster_authors = messages[m]
        a = ai.get(m, ("", "", ""))
        score = v3_score.get(m)
        triggers = sorted({t.lower() for t in TRIGGER.findall(text or "")})
        rows.append({"kelompok": group, "alasan": reason, "message_id": m, "platform": platform, "source_type": source_type,
                     "created_at": created_at, "text": text, "konteks_induk": parent_text.get(parent_id, "") if parent_id else "",
                     "like_count": likes, "cluster_size": cluster_size, "cluster_authors": cluster_authors,
                     "label_manusia": human.get(m, ""), "label_ai": a[0] or "", "ai_keyakinan": a[1] or "", "ai_catatan": a[2] or "",
                     "label_model_v3": v3_labels.get(m, ""), "skor_model_v3_SARA": round(score, 3) if score is not None else "",
                     "kata_pemicu": ", ".join(triggers), "cek_SARA": "", "label_lain_yang_benar": "", "catatan_cek": ""})
    # group order; inside group 3 the most doubtful first (low or missing model score), elsewhere by platform then time
    rows.sort(key=lambda r: (r["kelompok"], r["skor_model_v3_SARA"] if r["kelompok"].startswith("3") and r["skor_model_v3_SARA"] != ""
                             else (-1 if r["kelompok"].startswith("3") else 0), r["platform"], str(r["created_at"])))
    for n, row in enumerate(rows, 1):
        row["no"] = n

    with open(OUT / "sara-cek-ulang.csv", "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    groups = Counter(r["kelompok"] for r in rows)
    platforms = Counter((r["kelompok"], r["platform"]) for r in rows)
    triggers = Counter(t for r in rows for t in r["kata_pemicu"].split(", ") if t)
    write_xlsx(rows, groups, platforms, triggers)
    write_readme(groups, platforms, triggers, len(v3_score))
    print(dict(groups), "->", OUT)


def write_xlsx(rows, groups, platforms, triggers):
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    book = Workbook()
    sheet = book.active
    sheet.title = "cek ulang"
    sheet.append(COLUMNS)
    for row in rows:
        sheet.append([row[c] for c in COLUMNS])
    widths = {"no": 6, "kelompok": 22, "alasan": 28, "message_id": 18, "platform": 11, "source_type": 11, "created_at": 12, "text": 70,
              "konteks_induk": 45, "like_count": 8, "cluster_size": 8, "cluster_authors": 8, "label_manusia": 18, "label_ai": 18,
              "ai_keyakinan": 9, "ai_catatan": 35, "label_model_v3": 18, "skor_model_v3_SARA": 10, "kata_pemicu": 16, "cek_SARA": 12,
              "label_lain_yang_benar": 20, "catatan_cek": 35}
    header_fill, fill_fill = PatternFill("solid", fgColor="1F3A5F"), PatternFill("solid", fgColor="FFF4CC")
    for i, name in enumerate(COLUMNS, 1):
        letter = get_column_letter(i)
        sheet.column_dimensions[letter].width = widths.get(name, 12)
        cell = sheet.cell(row=1, column=i)
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = header_fill
        cell.alignment = Alignment(wrap_text=True, vertical="center")
        if name in ("text", "konteks_induk", "ai_catatan", "alasan"):
            for r in range(2, len(rows) + 2):
                sheet.cell(row=r, column=i).alignment = Alignment(wrap_text=True, vertical="top")
        if name in FILL:
            for r in range(2, len(rows) + 2):
                sheet.cell(row=r, column=i).fill = fill_fill
    sheet.freeze_panes = "I2"
    sheet.auto_filter.ref = f"A1:{get_column_letter(len(COLUMNS))}{len(rows) + 1}"
    check = DataValidation(type="list", formula1='"SARA,BUKAN,RAGU"', allow_blank=True)
    check.error, check.prompt = "Pilih SARA, BUKAN, atau RAGU", "SARA / BUKAN / RAGU"
    sheet.add_data_validation(check)
    column = get_column_letter(COLUMNS.index("cek_SARA") + 1)
    check.add(f"{column}2:{column}{len(rows) + 1}")
    labels = ("JUDOL_PROMO,JUDOL_DISKUSI,JUDOL_PARTISIPASI,TOXIC,KEKERASAN,HUKUMAN_MATI,SCAM,PORNO_SPAM,TUDUHAN,TEMPLAT,IKLAN,NONE")
    other = DataValidation(type="list", formula1=f'"{labels}"', allow_blank=True, showErrorMessage=False)
    sheet.add_data_validation(other)
    column = get_column_letter(COLUMNS.index("label_lain_yang_benar") + 1)
    other.add(f"{column}2:{column}{len(rows) + 1}")

    guide = book.create_sheet("panduan")
    for line in ["Cara mengisi", "1. Baca kolom text (dan konteks_induk kalau ada).",
                 "2. Isi cek_SARA: SARA, BUKAN, atau RAGU (dropdown).",
                 "3. Kalau BUKAN tapi ada label lain yang cocok (mis. TOXIC), isi label_lain_yang_benar.",
                 "4. Kolom catatan_cek untuk alasan singkat, wajib kalau RAGU.",
                 "5. Mulai dari kelompok 1 dan 2. Kelompok 3 sudah diurutkan dari yang paling diragukan model.",
                 "6. kata_pemicu hanya alat bantu baca, bukan label.", "", "Definisi", DEFINITION, "",
                 "Kelompok",
                 "1-manusia-SARA: kamu sudah melabeli SARA di web app; cek apakah sudah benar.",
                 "2-beda-pendapat: kamu, AI, dan model v3 tidak sepakat.",
                 "3-ai-SARA-belum-dicek: label AI bilang SARA, belum pernah dicek manusia.",
                 "4-model-SARA-sampel: model v3 bilang SARA, belum dinilai siapa pun (sampel per rentang skor)."]:
        guide.append([line])
    guide.column_dimensions["A"].width = 140
    for row in guide.iter_rows():
        row[0].alignment = Alignment(wrap_text=True)
    guide["A1"].font = guide["A9"].font = guide["A12"].font = Font(bold=True)

    summary = book.create_sheet("ringkasan")
    summary.append(["kelompok", "baris"])
    for g, n in sorted(groups.items()):
        summary.append([g, n])
    summary.append([])
    summary.append(["kelompok", "platform", "baris"])
    for (g, p), n in sorted(platforms.items()):
        summary.append([g, p, n])
    summary.append([])
    summary.append(["kata pemicu", "baris"])
    for t, n in triggers.most_common(30):
        summary.append([t, n])
    for letter in "ABC":
        summary.column_dimensions[letter].width = 26
    book.save(OUT / "sara-cek-ulang.xlsx")


def write_readme(groups, platforms, triggers, v3_total):
    lines = ["# sara-review: cek ulang label SARA", "",
             "**Berisi komentar orang lain. Simpan lokal, jangan dibagikan di luar tim.**", "",
             "| Berkas | Isi |", "|---|---|",
             "| `sara-cek-ulang.xlsx` | lembar `cek ulang` (isi kolom kuning), `panduan`, `ringkasan` |",
             "| `sara-cek-ulang.csv` | baris yang sama, untuk alat lain |", "",
             "| Kelompok | Baris | Artinya |", "|---|---|---|",
             f"| 1-manusia-SARA | {groups.get('1-manusia-SARA', 0):,} | kamu melabeli SARA di web app |",
             f"| 2-beda-pendapat | {groups.get('2-beda-pendapat', 0):,} | kamu, AI, dan model v3 tidak sepakat |",
             f"| 3-ai-SARA-belum-dicek | {groups.get('3-ai-SARA-belum-dicek', 0):,} | label AI SARA, belum dicek manusia; urut dari skor model terendah |",
             f"| 4-model-SARA-sampel | {groups.get('4-model-SARA-sampel', 0):,} | sampel dari {v3_total:,} tebakan SARA model v3 yang belum dinilai |",
             "", "## Kolom", "",
             "- `konteks_induk`: teks pesan yang dibalas (kalau pesan ini balasan).",
             "- `label_ai`, `ai_keyakinan`, `ai_catatan`: penilaian dengan bantuan AI (`labels-ai.jsonl`).",
             "- `label_model_v3`, `skor_model_v3_SARA`: tebakan encoder-v3; kosong berarti model tidak menebak SARA.",
             "- `kata_pemicu`: kata yang sering muncul di pesan SARA. Hanya alat bantu, bukan label.",
             "- Diisi: `cek_SARA` (SARA / BUKAN / RAGU), `label_lain_yang_benar`, `catatan_cek`.", "",
             "## Definisi", "", DEFINITION, "",
             "Kata pemicu terbanyak: " + ", ".join(f"{t} ({n})" for t, n in triggers.most_common(15)), ""]
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
