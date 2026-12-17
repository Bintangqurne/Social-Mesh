# %% [markdown]
# # EDA buzzer
#
# **Add Input:** dataset `buzzer-eda` (isi folder `data/export/buzzer-eda/`). CPU cukup, tanpa internet.
#
# Yang perlu diingat saat membaca hasilnya:
# - Buzzer adalah perilaku **akun**, jadi hampir semua analisis di sini per akun atau per klaster teks.
# - Belum ada label buzzer. `candidate_segment` hanyalah aturan eksplorasi, bukan kebenaran.
# - Label pesan (JUDOL_PROMO, TOXIC, SARA) adalah tebakan model.
# - `duplicate_ratio` sama dengan `cluster_share`: jangan dihitung sebagai dua sinyal.
# - Komentar YouTube umumnya tidak punya waktu presisi, jadi fitur waktu (burst, jam aktif) kosong di sana.
#
# Tabel dan gambar disimpan di `/kaggle/working/eda-buzzer/`.

# %%
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

INPUT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working")) / "eda-buzzer"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 220)
pd.set_option("display.max_colwidth", 120)

SEGMENTS = ["judol_spammer", "copypaste_campaign", "burst", "heavy_organic"]
FEATURES = ["messages", "threads", "active_span_days", "max_burst_5min", "median_gap_seconds", "gap_variation", "hour_entropy",
            "reply_ratio", "url_ratio", "gambling_lexicon_ratio", "min_account_age_days", "cluster_share", "coord_share"]


def find_file(name):
    hits = sorted(INPUT.rglob(name))
    if not hits:
        raise FileNotFoundError(f"{name} tidak ditemukan di {INPUT}: pasang dataset buzzer-eda lewat Add Input.")
    return hits[0]


def save(table, name):
    table.to_csv(OUT / f"{name}.csv")
    return table


def savefig(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=130)
    plt.show()
    plt.close()

# %% [markdown]
# ## 1. Muat data

# %%
accounts = pd.read_csv(find_file("accounts.csv"), dtype={"authorKey": "string", "platform": "category", "candidate_segment": "string",
                                                        "buzzer_label": "string", "buzzer_type": "string"})
accounts["candidate_segment"] = accounts["candidate_segment"].fillna("")
for segment in SEGMENTS:
    accounts[f"is_{segment}"] = accounts["candidate_segment"].str.split("|").apply(lambda tags: segment in tags)
accounts["is_none"] = accounts["candidate_segment"] == ""

clusters = pd.read_csv(find_file("clusters.csv"), dtype={"cluster_id": "string", "platforms": "string", "sample_text": "string"})
sample = pd.read_csv(find_file("annotation-sample.csv"), dtype="string")

messages = pd.read_csv(find_file("messages.csv.gz"),
                       usecols=["platform", "source_type", "authorKey", "thread", "time", "time_precision", "is_reply", "cluster_id",
                                "cluster_authors", "labels"],
                       dtype={"platform": "category", "source_type": "category", "authorKey": "string", "thread": "string", "time": "string",
                              "time_precision": "category", "is_reply": "int8", "cluster_id": "string", "cluster_authors": "int32",
                              "labels": "string"})
messages["labels"] = messages["labels"].fillna("")
print(f"akun {len(accounts):,} | pesan {len(messages):,} | klaster {len(clusters):,} | sampel anotasi {len(sample):,}")

# %% [markdown]
# ## 2. Gambaran data
# Berapa akun dan pesan per platform, seberapa aktif akunnya, dan seberapa banyak fitur waktu yang kosong.

# %%
overview = accounts.groupby("platform", observed=True).agg(
    akun=("authorKey", "size"), pesan=("messages", "sum"), median_pesan=("messages", "median"),
    p90_pesan=("messages", lambda s: s.quantile(0.9)), max_pesan=("messages", "max"))
overview["porsi_akun"] = (overview["akun"] / overview["akun"].sum()).round(3)
display(save(overview, "01-platform-overview"))

bins = [1, 2, 4, 9, 19, 49, 99, 10 ** 9]
names = ["2", "3-4", "5-9", "10-19", "20-49", "50-99", ">=100"]
accounts["kelas_pesan"] = pd.cut(accounts["messages"], bins=bins, labels=names)
activity = pd.crosstab(accounts["kelas_pesan"], accounts["platform"])
display(save(activity, "02-messages-per-account"))

missing = accounts.groupby("platform", observed=True)[["max_burst_5min", "hour_entropy", "gap_variation", "min_account_age_days"]] \
    .apply(lambda g: g.isna().mean().round(3))
print("Porsi akun yang fiturnya KOSONG (1.0 = semua kosong):")
display(save(missing, "03-missing-features"))

# %% [markdown]
# ## 3. Fitur perilaku per platform
# Kuantil tiap fitur. Angka p99 menunjukkan ekor: di situlah akun yang tidak wajar biasanya berada.

# %%
quantiles = accounts.groupby("platform", observed=True)[FEATURES].quantile([0.5, 0.9, 0.99]).round(3)
quantiles.index = quantiles.index.set_names(["platform", "kuantil"])
display(save(quantiles, "04-feature-quantiles"))

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, feature in zip(axes.ravel(), ["messages", "max_burst_5min", "hour_entropy", "coord_share", "url_ratio", "min_account_age_days"]):
    for platform, group in accounts.groupby("platform", observed=True):
        values = group[feature].dropna()
        if len(values) < 50:
            continue
        if feature in ("messages", "max_burst_5min", "min_account_age_days"):
            values = np.log10(values.clip(lower=0) + 1)
        ax.hist(values, bins=40, histtype="step", density=True, label=str(platform))
    ax.set_title(feature + (" (log10(x+1))" if feature in ("messages", "max_burst_5min", "min_account_age_days") else ""))
    ax.set_yscale("log")
axes[0, 0].legend(fontsize=8)
savefig("05-feature-distributions")

# %% [markdown]
# ## 4. Segmen kandidat
# Aturan: `judol_spammer` (>= 1 pesan JUDOL_PROMO), `copypaste_campaign` (>= 3 pesan dan >= 50% di klaster >= 10 akun),
# `burst` (>= 10 pesan dalam 5 menit), `heavy_organic` (>= 20 pesan, duplikat < 10%, tanpa klaster >= 10 akun; pembanding).

# %%
flags = [f"is_{s}" for s in SEGMENTS] + ["is_none"]
segment_counts = accounts.groupby("platform", observed=True)[flags].sum().astype(int)
segment_counts.index = segment_counts.index.astype(str)  # a categorical index cannot take the extra "SEMUA" row
segment_counts.loc["SEMUA"] = segment_counts.sum()
display(save(segment_counts, "06-segment-counts"))

overlap = pd.DataFrame({a: {b: int((accounts[f"is_{a}"] & accounts[f"is_{b}"]).sum()) for b in SEGMENTS} for a in SEGMENTS})
print("Tumpang tindih antar segmen (jumlah akun yang masuk keduanya):")
display(save(overlap, "07-segment-overlap"))

profile = pd.DataFrame({s: accounts.loc[accounts[f"is_{s}"], FEATURES].median() for s in SEGMENTS + ["none"]}).round(3)
print("Median fitur per segmen (bandingkan dengan heavy_organic dan none):")
display(save(profile, "08-segment-profile"))

label_profile = pd.DataFrame({s: accounts.loc[accounts[f"is_{s}"], ["n_judol_promo", "n_templat", "n_toxic", "n_sara"]].gt(0).mean()
                              for s in SEGMENTS + ["none"]}).round(3)
print("Porsi akun yang punya >= 1 pesan berlabel (label model):")
display(save(label_profile, "09-segment-labels"))

# %% [markdown]
# ## 5. Klaster teks
# Teks yang sama diposting oleh banyak akun. Banyak akun dalam rentang waktu pendek mengarah ke koordinasi;
# banyak akun dalam rentang tahunan lebih mungkin ungkapan umum ("mantap pak", doa, slogan).

# %%
clusters["span_hours"] = clusters["span_minutes"] / 60
clusters["kelas_akun"] = pd.cut(clusters["accounts"], bins=[0, 1, 2, 4, 9, 49, 99, 10 ** 9], labels=["1", "2", "3-4", "5-9", "10-49", "50-99", ">=100"])
cluster_overview = clusters.groupby("kelas_akun", observed=True).agg(
    klaster=("cluster_id", "size"), pesan=("messages", "sum"), median_rentang_jam=("span_hours", "median"),
    porsi_dalam_1_jam=("span_hours", lambda s: (s <= 1).mean()), median_akun_muda=("young_account_share", "median")).round(3)
display(save(cluster_overview, "10-cluster-overview"))

fig, ax = plt.subplots(figsize=(8, 6))
shown = clusters.dropna(subset=["span_minutes"])
ax.scatter(shown["accounts"], shown["span_minutes"].clip(lower=0.1) / 60, s=6, alpha=0.3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("jumlah akun di klaster")
ax.set_ylabel("rentang waktu (jam)")
ax.set_title("Kanan-bawah = banyak akun dalam waktu singkat (kandidat koordinasi)")
savefig("11-cluster-size-vs-span")

columns = ["accounts", "messages", "threads", "platforms", "span_hours", "young_account_share", "sample_text"]
print("30 klaster terbesar menurut jumlah akun:")
display(save(clusters.sort_values("accounts", ascending=False).head(30)[columns].round(2), "12-top-clusters-by-accounts"))
fast = clusters[(clusters["accounts"] >= 10) & (clusters["span_hours"] <= 24)]
print(f"Klaster >= 10 akun dalam <= 24 jam: {len(fast):,}. 30 teratas:")
display(save(fast.sort_values("accounts", ascending=False).head(30)[columns].round(2), "13-fast-clusters"))

# %% [markdown]
# ## 6. Koordinasi antar akun
# Dua akun yang memposting teks yang sama di **beberapa** klaster berbeda lebih sulit dijelaskan sebagai kebetulan.
# Dihitung hanya untuk klaster 10 sampai 300 akun (klaster raksasa biasanya ungkapan umum dan membuat hitungan pasangan meledak).

# %%
coordinated = messages[(messages["cluster_authors"] >= 10) & messages["cluster_id"].notna()]
membership = coordinated[["authorKey", "cluster_id"]].drop_duplicates()
per_account = membership.groupby("authorKey").size()
print(f"akun yang ikut >= 1 klaster (>= 10 akun): {len(per_account):,}; ikut >= 2: {(per_account >= 2).sum():,}; ikut >= 5: {(per_account >= 5).sum():,}")
display(save(per_account.clip(upper=20).value_counts().sort_index().rename("akun").to_frame(), "14-clusters-per-account"))

sizes = membership.groupby("cluster_id").size()
usable = membership[membership["authorKey"].isin(per_account[per_account >= 2].index)]
limit = 300
while True:  # the pair table grows with the square of the cluster size: shrink the size limit until it fits in memory
    kept = sizes[(sizes >= 10) & (sizes <= limit)].index
    candidate = usable[usable["cluster_id"].isin(kept)]
    expected = int((candidate.groupby("cluster_id").size() ** 2).sum())
    if expected <= 40_000_000 or limit <= 30:
        break
    limit = int(limit * 0.7)
usable = candidate
print(f"klaster dipakai untuk pasangan: sampai {limit} akun per klaster; perkiraan baris pasangan {expected:,}")
pairs = usable.merge(usable, on="cluster_id")
pairs = pairs[pairs["authorKey_x"] < pairs["authorKey_y"]]
pair_counts = pairs.groupby(["authorKey_x", "authorKey_y"]).size().rename("klaster_bersama")
repeated = pair_counts[pair_counts >= 2].reset_index()
print(f"pasangan akun yang berbagi >= 2 klaster: {len(repeated):,}; >= 3 klaster: {(repeated['klaster_bersama'] >= 3).sum():,}")

in_pairs = pd.concat([repeated["authorKey_x"], repeated["authorKey_y"]]).value_counts().rename("jumlah_pasangan")
network = accounts.set_index("authorKey").join(in_pairs, how="inner")
print(f"akun yang punya >= 1 pasangan berulang: {len(network):,}")
display(save(network.groupby("platform", observed=True).agg(akun=("jumlah_pasangan", "size"), median_pasangan=("jumlah_pasangan", "median"),
                                                           median_pesan=("messages", "median"), median_coord_share=("coord_share", "median")),
             "15-repeated-pair-accounts"))
network.sort_values("jumlah_pasangan", ascending=False).head(500)[["platform", "messages", "coord_share", "candidate_segment", "jumlah_pasangan"]] \
    .to_csv(OUT / "16-most-connected-accounts.csv")

# %% [markdown]
# ## 7. Pola waktu
# Hanya pesan dengan waktu presisi (umumnya X, Threads, TikTok live, YouTube live). Jam dalam UTC; WIB = UTC + 7.

# %%
precise = messages[messages["time_precision"] != "coarse"].copy()
precise["waktu"] = pd.to_datetime(precise["time"], errors="coerce", utc=True)
precise = precise.dropna(subset=["waktu"])
precise["jam_wib"] = (precise["waktu"].dt.hour + 7) % 24
segment_of = accounts.set_index("authorKey")[[f"is_{s}" for s in SEGMENTS]]
precise = precise.join(segment_of, on="authorKey")
print(f"pesan dengan waktu presisi: {len(precise):,} dari {len(messages):,}")
display(precise.groupby("platform", observed=True).size().rename("pesan_presisi").to_frame())

hourly = pd.DataFrame({s: precise.loc[precise[f"is_{s}"].fillna(False), "jam_wib"].value_counts(normalize=True).sort_index() for s in SEGMENTS})
hourly["semua"] = precise["jam_wib"].value_counts(normalize=True).sort_index()
display(save(hourly.round(4), "17-hour-of-day"))
hourly.plot(figsize=(11, 4), marker="o", title="Porsi pesan per jam (WIB) menurut segmen")
plt.xlabel("jam (WIB)")
savefig("18-hour-of-day")

daily = precise.set_index("waktu").groupby("platform", observed=True).resample("D").size().unstack(0).fillna(0)
daily.tail(120).plot(figsize=(12, 4), title="Pesan per hari (120 hari terakhir dalam data)")
savefig("19-daily-volume")

# %% [markdown]
# ## 8. Label pesan dan segmen
# Apakah akun kandidat lebih sering memposting pesan toksik, SARA, atau promo judol? (label model)

# %%
for label in ("JUDOL_PROMO", "TOXIC", "SARA", "TEMPLAT"):
    messages[label] = messages["labels"].str.contains(label, regex=False)
by_platform = messages.groupby("platform", observed=True)[["JUDOL_PROMO", "TOXIC", "SARA", "TEMPLAT"]].mean().round(4)
print("Porsi pesan berlabel per platform:")
display(save(by_platform, "20-label-share-by-platform"))

totals = accounts[["n_judol_promo", "n_toxic", "n_sara", "n_templat", "messages"]]
shares = pd.DataFrame({s: totals[accounts[f"is_{s}"]].sum() for s in SEGMENTS + ["none"]})
shares = (shares.drop(index="messages") / shares.loc["messages"]).round(4)
print("Porsi pesan berlabel menurut segmen akun:")
display(save(shares, "21-label-share-by-segment"))

top_toxic = accounts[accounts["messages"] >= 20].assign(toxic_share=lambda d: d["n_toxic"] / d["messages"]) \
    .sort_values("toxic_share", ascending=False).head(200)
top_toxic[["authorKey", "platform", "messages", "toxic_share", "coord_share", "candidate_segment"]].to_csv(OUT / "22-most-toxic-accounts.csv", index=False)
print("Akun >= 20 pesan dengan porsi toksik tertinggi disimpan di 22-most-toxic-accounts.csv")

# %% [markdown]
# ## 9. Bila sudah ada penilaian akun
# Penilaian dibuat di web (`/buzzer`), digabung dengan `merge_buzzer_labels.py`, lalu masuk ke kolom `buzzer_label` di `accounts.csv`
# saat dataset dibangun ulang. Nilainya: `judol`, `buzzer`, `normal`, `buang`, `ragu`. Sel ini dilewati selama kolom itu kosong.

# %%
verdicts = accounts[accounts["buzzer_label"].fillna("").isin(["judol", "buzzer", "normal"])]
if verdicts.empty:
    print("Belum ada penilaian: kolom buzzer_label di accounts.csv masih kosong. Sel ini dilewati.")
else:
    merged = verdicts.merge(sample[["authorKey", "sampled_from"]], on="authorKey", how="left")
    print(f"akun dinilai (judol/buzzer/normal): {len(merged):,}")
    by_segment = pd.crosstab(merged["sampled_from"].fillna("?"), merged["buzzer_label"])
    by_segment["dinilai"] = by_segment.sum(axis=1)
    for label in ("judol", "buzzer", "normal"):
        if label in by_segment:
            by_segment[f"porsi_{label}"] = (by_segment[label] / by_segment["dinilai"]).round(3)
    print("Isi tiap segmen kandidat menurut penilai (jumlah dinilai kecil: baca bersama kolom 'dinilai'):")
    display(save(by_segment, "23-segment-vs-verdict"))
    print("Median fitur menurut penilaian:")
    display(save(merged.groupby("buzzer_label")[FEATURES].median().round(3).T, "24-features-by-verdict"))
    display(save(pd.crosstab(merged["buzzer_label"], merged["platform"]), "25-verdict-by-platform"))

# %%
print("Berkas hasil:")
for path in sorted(OUT.iterdir()):
    print("  ", path.name)
