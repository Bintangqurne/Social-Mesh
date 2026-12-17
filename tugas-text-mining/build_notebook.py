"""Generate buzzer_text_mining.ipynb from the cells below, then execute it so every output is stored in the file.

    .venv\\Scripts\\python.exe build_notebook.py            build + execute
    .venv\\Scripts\\python.exe build_notebook.py --no-run   build only

Analysis paragraphs live in analysis.md (sections '## key'); a cell `analysis("key")` below inserts the paragraph if present.
"""

import argparse
import re
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE / "buzzer_text_mining.ipynb"
ANALYSIS_FILE = HERE / "analysis.md"

cells = []


def md(text):
    cells.append(nbformat.v4.new_markdown_cell(text.strip("\n")))


def code(text):
    cells.append(nbformat.v4.new_code_cell(text.strip("\n")))


def load_analysis():
    if not ANALYSIS_FILE.exists():
        return {}
    parts = re.split(r"^## (\S+)\s*$", ANALYSIS_FILE.read_text(encoding="utf-8"), flags=re.M)
    return {parts[i]: parts[i + 1].strip() for i in range(1, len(parts), 2)}


ANALYSIS = load_analysis()
FINETUNE_CODE = (HERE / "finetune_cell.py").read_text(encoding="utf-8")


def analysis(key):
    if ANALYSIS.get(key):
        md(ANALYSIS[key])


# ---------------------------------------------------------------------------------------------------------------------------
md("""
# Deteksi Akun Buzzer di Media Sosial Indonesia dengan Text Mining

| Keterangan | Isi |
|---|---|
| **Masalah** | Membedakan akun **buzzer** (akun yang ikut kampanye terkoordinasi: menyebar narasi/tagar seragam, memuji atau menyerang pihak tertentu secara berulang) dari akun **normal** |
| **Data** | 1.115 akun dan 18.892 pesan dari X, YouTube, dan Threads (subset korpus Social-Mesh yang dikumpulkan tahun 2026) |
| **Unit analisis** | Akun (satu akun = satu dokumen gabungan dari semua pesannya) |
| **Metode text mining** | Preprocessing bahasa Indonesia (normalisasi slang, stopword, stemming Sastrawi), TF-IDF, chi-square, topic modeling NMF, deteksi narasi kembar, kemiripan antarpesan |
| **Embedding** | TF-IDF, Word2Vec, FastText, IndoBERT, IndoBERTweet |
| **Model** | Naive Bayes, Logistic Regression, SVM, Random Forest, MLP, kNN pada teks/embedding, fitur perilaku, dan gabungannya |
| **Evaluasi** | Validasi silang per komunitas di data latih + **data uji gold** (150 akun yang tidak pernah dipakai melatih) |

**Dataset** disertakan di folder `data/` (lihat bagian 1 dan `README.md`). Notebook ini berjalan dari awal sampai akhir hanya dengan isi folder ini.
""")

md("""
## 0. Setup Library

| Library | Kegunaan |
|---|---|
| `pandas`, `numpy` | Mengolah tabel data |
| `matplotlib`, `seaborn`, `wordcloud` | Visualisasi |
| `nltk` | Daftar stopword bahasa Indonesia |
| `PySastrawi` | Stemming bahasa Indonesia |
| `scikit-learn` | TF-IDF, chi-square, NMF, t-SNE, model klasifikasi, evaluasi |
| `gensim` | Word2Vec dan FastText |
| `torch`, `transformers` | IndoBERT dan IndoBERTweet (hanya bila `data/embeddings/` belum ada) |

Semua versi ada di `requirements.txt`. Jika library belum terpasang: `pip install -r requirements.txt`.
""")

code(r"""
import re
import time
import warnings
from collections import Counter
from functools import lru_cache

import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
import seaborn as sns
from IPython.display import display
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from wordcloud import WordCloud

warnings.filterwarnings('ignore', category=FutureWarning)
SEED = 42
np.random.seed(SEED)
pd.set_option('display.max_colwidth', 110)
pd.set_option('display.width', 200)
sns.set_theme(style='whitegrid')
plt.rcParams['figure.dpi'] = 100

try:
    nltk.corpus.stopwords.words('indonesian')
except LookupError:
    nltk.download('stopwords', quiet=True)

DATA_DIR = 'data'
LABELS = ['buzzer', 'normal', 'judol', 'ragu', 'buang']
COLORS = {'buzzer': '#d62728', 'normal': '#1f77b4', 'judol': '#ff7f0e', 'ragu': '#7f7f7f', 'buang': '#bcbd22'}
print('pandas', pd.__version__, '| numpy', np.__version__, '| nltk', nltk.__version__)
""")

# ---------------------------------------------------------------------------------------------------------------------------
md("""
## 1. Dataset

### 1.1 Sumber dan Cara Pengumpulan
Data diambil dari korpus **Social-Mesh**, hasil scraping komentar publik YouTube, X, Threads, dan TikTok live tentang isu politik dan
judi online Indonesia (sekitar 4,6 juta pesan). Untuk tugas ini diambil subset akun yang sudah dinilai manusia:

| Bagian (`split`) | Isi | Cara memilih akun | Sumber label |
|---|---|---|---|
| `latih` | 965 akun | Ronde 1: akun dengan ≥3 pesan dari segmen kandidat (copy-paste, burst, judol, pembanding organik). Ronde 2: akun dari komunitas jaringan dan skor model awal | Penilai utama (Kim); akun yang ia beri `ragu` diisi penilaian penilai lain (dilon/Bintang) bila ada |
| `uji_gold` | 150 akun | Acak dari akun yang belum pernah dinilai, 50 per kelompok skor (tinggi, menengah, rendah) | Dua penilai (A dan B) menilai terpisah tanpa melihat skor; dipakai hanya yang **A = B** |

**Privasi:** ID akun (`authorKey`) adalah hash HMAC dengan salt rahasia; @mention diganti `@user`; tautan dipotong menjadi domain
(`<url:domain>`); ID pesan dan ID thread asli dibuang. Dataset dibuat dengan `prepare_dataset.py` dari repositori Social-Mesh.

### 1.2 Definisi Label (per akun, bukan per pesan)

| Label | Arti |
|---|---|
| `buzzer` | Ikut narasi terkoordinasi: teks/tagar seragam, pujian/serangan berulang ke satu pihak, pola waktu serempak |
| `normal` | Opini pribadi yang bervariasi, gaya bahasa personal |
| `judol` | Promosi judi online (slot, togel) |
| `ragu` | Penilai tidak yakin |
| `buang` | Di luar cakupan (bahasa asing, crypto, akun bot non-politik) |

Tugas utama klasifikasi: **`buzzer` (1) lawan `normal` (0)**. Label lain dipakai di EDA.
""")

code(r"""
accounts = pd.read_csv(f'{DATA_DIR}/accounts.csv', dtype={'community_id': str, 'round': str})
messages = pd.read_csv(f'{DATA_DIR}/messages.csv.gz', dtype={'thread': str})
print('accounts :', accounts.shape)
print('messages :', messages.shape)
display(accounts[['authorKey', 'platform', 'split', 'sampled_from', 'label', 'label_source', 'messages', 'coord_share',
                  'duplicate_ratio', 'followers']].head())
display(messages[['authorKey', 'platform', 'source_type', 'created_at', 'text', 'cluster_authors']].head())
""")

md("""
### 1.3 Kamus Kolom Utama

**`accounts.csv`** (satu baris per akun)

| Kolom | Arti |
|---|---|
| `split`, `round`, `sampled_from` | Bagian data, ronde penilaian, dan segmen asal akun |
| `label`, `label_type`, `label_source` | Label akhir, jenis buzzer (bila ada), asal label |
| `label_A`, `label_B` | Label dua penilai gold test (kosong untuk data latih) |
| `messages`, `threads`, `active_span_days` | Jumlah pesan, jumlah thread, rentang hari aktif di korpus |
| `duplicate_ratio`, `coord_share` | Porsi pesan yang teksnya muncul lagi di korpus / diposting ≥10 akun berbeda |
| `max_burst_5min`, `median_gap_seconds`, `hour_entropy` | Pola waktu: pesan terbanyak dalam 5 menit, jeda median, sebaran jam |
| `followers`, `following`, `account_age_days`, `has_default_avatar`, ... | Profil akun |
| `co_thread_partners`, `co_text_partners`, `co_tag_partners`, `community_size`, ... | Jaringan: berapa akun lain yang sering muncul bersama |

**`messages.csv.gz`** (satu baris per pesan, maks. 300 pesan per akun)

| Kolom | Arti |
|---|---|
| `authorKey` | Penghubung ke `accounts.csv` |
| `source_type` | `post`, `reply`, atau `comment` |
| `thread` | Hash thread/video tempat pesan muncul |
| `created_at`, `time_precision` | Waktu (UTC); `coarse` = hanya perkiraan |
| `text` | Teks pesan |
| `cluster_authors` | Berapa akun berbeda yang memposting teks yang sama di seluruh korpus |
| `model_labels` | Label pesan dari model lain (JUDOL_PROMO, TOXIC, TEMPLAT, ...); hanya untuk EDA |
""")

# ---------------------------------------------------------------------------------------------------------------------------
md("""
## 2. Pemeriksaan dan Pembersihan Data
Sebelum analisis dicek: duplikat, nilai kosong, teks kosong, konsistensi akun–pesan, dan format waktu.
""")

code(r"""
print('Duplikat baris pesan       :', messages.duplicated().sum())
print('Duplikat authorKey (akun)  :', accounts['authorKey'].duplicated().sum())
messages = messages.drop_duplicates().reset_index(drop=True)
messages['text'] = messages['text'].fillna('').astype(str)
print('Pesan dengan teks kosong   :', messages['text'].str.strip().eq('').sum())
print('Pesan tanpa akun di tabel  :', (~messages['authorKey'].isin(accounts['authorKey'])).sum())
print('Akun tanpa pesan           :', (~accounts['authorKey'].isin(messages['authorKey'])).sum())
print('Akun di latih DAN uji gold :', len(set(accounts.loc[accounts.split == 'latih', 'authorKey'])
                                         & set(accounts.loc[accounts.split == 'uji_gold', 'authorKey'])))

messages['created_at'] = pd.to_datetime(messages['created_at'], utc=True, format='ISO8601')
messages['jam_wib'] = (messages['created_at'] + pd.Timedelta(hours=7)).dt.hour
messages = messages.merge(accounts[['authorKey', 'split', 'label']], on='authorKey', how='left')
print('Rentang waktu pesan        :', messages['created_at'].min().date(), 's/d', messages['created_at'].max().date())
print('Pesan per tahun            :', messages['created_at'].dt.year.value_counts().sort_index().to_dict())

missing = accounts.isna().mean().mul(100).round(1)
display(missing[missing > 0].sort_values(ascending=False).to_frame('% kosong').T)
""")

md("""
**Penanganan nilai kosong:** `label_A`/`label_B` memang hanya ada di data uji; `community_*` kosong untuk akun yang tidak masuk komunitas
jaringan (bukan data hilang, artinya "tidak punya komunitas"); fitur waktu (`gap_variation`, `median_reply_seconds`) kosong bila akun
punya terlalu sedikit pesan bertanggal presisi. Pada pemodelan, nilai kosong numerik diisi **median data latih** dan diberi kolom
penanda (*missing indicator*) supaya model tahu nilainya tidak tersedia. Akun uji gold yang labelnya berbeda antara A dan B
(`label` kosong) tidak dipakai untuk evaluasi.
""")

# ---------------------------------------------------------------------------------------------------------------------------
md("""
## 3. Exploratory Data Analysis (EDA)

Tujuan EDA: mengenal data sebelum dimodelkan.
1. Seimbang tidaknya label, dan seberapa konsisten penilai.
2. Perbedaan **perilaku** (jumlah pesan, waktu, duplikasi) antarlabel.
3. Perbedaan **isi teks** (kata, tagar, domain, narasi) antarlabel.

### 3.1 Distribusi Label dan Kesepakatan Penilai
""")

code(r"""
table = pd.crosstab(accounts['label'].fillna('(A≠B)'), accounts['split'], margins=True, margins_name='Total')
display(table)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, (split, group) in zip(axes, accounts.groupby('split')):
    counts = group['label'].fillna('(A≠B)').value_counts()
    counts = counts.reindex([l for l in LABELS + ['(A≠B)'] if l in counts.index])
    bars = ax.bar(counts.index, counts.values, color=[COLORS.get(l, '#dddddd') for l in counts.index])
    ax.bar_label(bars, labels=[f'{v}\n({v / counts.sum():.0%})' for v in counts.values], fontsize=8)
    ax.set_title(f'Distribusi label: {split} ({len(group)} akun)')
    ax.set_ylim(0, counts.max() * 1.25)
plt.tight_layout()
plt.show()
""")

code(r"""
gold = accounts[accounts['split'] == 'uji_gold']
agree = (gold['label_A'] == gold['label_B']).mean()
kappa = cohen_kappa_score(gold['label_A'], gold['label_B'])
print(f'Uji gold: A dan B sepakat {agree:.1%} akun, Cohen kappa = {kappa:.3f}')
display(pd.crosstab(gold['label_A'], gold['label_B'], rownames=['Penilai A'], colnames=['Penilai B']))
print('Asal label data latih:')
display(accounts.loc[accounts['split'] == 'latih', 'label_source'].value_counts().to_frame('akun'))
""")
analysis("label")

md("### 3.2 Aktivitas Akun dan Panjang Pesan per Label")

code(r"""
labeled = accounts[accounts['label'].isin(LABELS)]
messages['n_kata'] = messages['text'].str.split().str.len()
msg_lab = messages[messages['label'].isin(LABELS)]

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
sns.boxplot(data=labeled, x='label', y='messages_in_file', order=LABELS, hue='label', palette=COLORS, ax=axes[0], legend=False)
axes[0].set_yscale('log'); axes[0].set_title('Jumlah pesan per akun (skala log)'); axes[0].set_ylabel('pesan')
sns.boxplot(data=msg_lab, x='label', y='n_kata', order=LABELS, hue='label', palette=COLORS, ax=axes[1], legend=False,
            showfliers=False)
axes[1].set_title('Panjang pesan (kata), tanpa pencilan'); axes[1].set_ylabel('kata per pesan')
plt.tight_layout(); plt.show()

summary = labeled.groupby('label').agg(akun=('authorKey', 'size'), median_pesan=('messages_in_file', 'median'))
summary['median_kata_per_pesan'] = msg_lab.groupby('label')['n_kata'].median()
summary['porsi_balasan'] = msg_lab.assign(reply=msg_lab['source_type'].eq('reply')).groupby('label')['reply'].mean().round(2)
display(summary.reindex(LABELS))
""")
analysis("aktivitas")

md("""
### 3.3 Fitur Perilaku dan Jaringan per Label
Fitur-fitur ini dihitung dari seluruh korpus (bukan hanya pesan di file). Banyak yang sangat miring (*heavy-tailed*), jadi
ditampilkan dengan `log(1 + x)`.
""")

code(r"""
behaviour = ['coord_share', 'duplicate_ratio', 'max_burst_5min', 'min_account_age_days', 'followers', 'co_thread_partners',
             'posts_per_day', 'hour_entropy']
main3 = labeled[labeled['label'].isin(['buzzer', 'normal', 'judol'])]
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, column in zip(axes.ravel(), behaviour):
    sns.boxplot(x=main3['label'], y=np.log1p(main3[column].clip(lower=0)), order=['buzzer', 'normal', 'judol'], hue=main3['label'],
                palette=COLORS, ax=ax, legend=False, showfliers=False)
    ax.set_title(column); ax.set_xlabel(''); ax.set_ylabel('log(1+x)')
plt.suptitle('Fitur perilaku & jaringan per label', y=1.01)
plt.tight_layout(); plt.show()
display(main3.groupby('label')[behaviour].median().round(3).T)
""")
analysis("perilaku")

md("### 3.4 Pola Waktu Posting (Jam WIB)")

code(r"""
timed = msg_lab[(msg_lab['time_precision'] == 'second') & msg_lab['label'].isin(['buzzer', 'normal', 'judol'])]
hourly = timed.groupby('label')['jam_wib'].value_counts(normalize=True).unstack(0).reindex(range(24)).fillna(0)
ax = hourly[['buzzer', 'normal', 'judol']].plot(figsize=(12, 3.8), color=[COLORS[l] for l in ['buzzer', 'normal', 'judol']], marker='o')
ax.set_xticks(range(24)); ax.set_xlabel('jam (WIB)'); ax.set_ylabel('porsi pesan'); ax.set_title('Sebaran jam posting per label')
plt.show()

# Seberapa serempak: berapa pesan akun jatuh di menit yang sama dengan akun lain berlabel sama di thread yang sama
timed = timed.assign(menit=timed['created_at'].dt.floor('min'))
same_minute = timed.groupby(['thread', 'menit'])['authorKey'].transform('nunique')
print('Porsi pesan yang diposting di thread & menit yang sama dengan >=1 akun lain dalam data:')
display(timed.assign(serempak=same_minute.ge(2)).groupby('label')['serempak'].mean().round(3).to_frame('porsi'))
""")
analysis("waktu")

md("""
### 3.5 Teks Kembar dan Template
`cluster_authors` = berapa akun berbeda di seluruh korpus yang memposting teks yang sama persis. Teks yang diposting banyak akun adalah
tanda kuat narasi terkoordinasi (*copy-paste campaign*).
""")

code(r"""
msg_lab = msg_lab.assign(kembar_2=msg_lab['cluster_authors'].ge(2), kembar_10=msg_lab['cluster_authors'].ge(10),
                         template=msg_lab['model_labels'].str.contains('TEMPLAT', na=False))
display(msg_lab.groupby('label')[['kembar_2', 'kembar_10', 'template']].mean().reindex(LABELS).round(3)
        .rename(columns={'kembar_2': 'teks dipakai >=2 akun', 'kembar_10': 'teks dipakai >=10 akun', 'template': 'pesan template'}))
""")

md("### 3.6 Tagar dan Tautan per Label")

code(r"""
HASHTAG_RE = re.compile(r'#(\w+)')
DOMAIN_RE = re.compile(r'<url:([^>]+)>')

def top_items(pattern, label, n=10):
    found = msg_lab.loc[msg_lab['label'] == label, 'text'].str.findall(pattern).explode().dropna().str.lower()
    return [f'{item} ({count})' for item, count in Counter(found).most_common(n)]

frame = pd.DataFrame({label: pd.Series(top_items(HASHTAG_RE, label)) for label in ['buzzer', 'normal', 'judol']})
print('Tagar teratas (jumlah pesan):'); display(frame.fillna(''))
domains = msg_lab['text'].str.findall(DOMAIN_RE).explode().dropna().value_counts()
print('Domain tautan:', domains.head(5).to_dict(), '-> hampir semua tautan X dipendekkan ke t.co, jadi domain tidak informatif;'
      ' yang dipakai cukup ada/tidaknya tautan.')

per_msg = msg_lab.assign(n_tagar=msg_lab['text'].str.count(r'#\w+'), ada_url=msg_lab['text'].str.contains('<url:'))
display(per_msg.groupby('label')[['n_tagar', 'ada_url']].mean().reindex(LABELS).round(3)
        .rename(columns={'n_tagar': 'rata2 tagar per pesan', 'ada_url': 'porsi pesan bertautan'}))
""")
analysis("tagar")

md("""
### 3.7 Kata Dominan per Label
Untuk EDA dipakai tokenisasi sederhana (huruf kecil, hanya kata alfabet ≥3 huruf, tanpa stopword NLTK). Preprocessing lengkap ada di
bagian 4.
""")

code(r"""
STOP_EDA = set(nltk.corpus.stopwords.words('indonesian')) | {'user', 'url', 'yg', 'ga', 'gak', 'aja', 'nya', 'tdk', 'sdh', 'udah',
                                                             'amp', 'kalo', 'http', 'https', 'dgn', 'utk', 'jg'}

def eda_tokens(text):
    text = DOMAIN_RE.sub(' ', text.lower())
    return [t for t in re.findall(r'[a-z]{3,}', text) if t not in STOP_EDA]

word_counts = {label: Counter(t for text in msg_lab.loc[msg_lab['label'] == label, 'text'] for t in eda_tokens(text))
               for label in ['buzzer', 'normal', 'judol']}
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, (label, counter) in zip(axes, word_counts.items()):
    words, counts = zip(*counter.most_common(15))
    ax.barh(words[::-1], counts[::-1], color=COLORS[label]); ax.set_title(f'15 kata teratas: {label}')
plt.tight_layout(); plt.show()
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
cmaps = {'buzzer': 'Reds', 'normal': 'Blues', 'judol': 'Oranges'}
for ax, (label, counter) in zip(axes, word_counts.items()):
    cmap = plt.get_cmap(cmaps[label])
    color = lambda *args, **kwargs: tuple(int(255 * c) for c in cmap(np.random.uniform(0.55, 1.0))[:3])   # hindari warna terlalu pucat
    cloud = WordCloud(width=600, height=400, background_color='white', color_func=color, random_state=SEED,
                      max_words=80).generate_from_frequencies(counter)
    ax.imshow(cloud, interpolation='bilinear'); ax.axis('off'); ax.set_title(f'Word cloud: {label}', fontsize=14)
plt.tight_layout(); plt.show()
""")

md("""
Kata yang sering muncul belum tentu **pembeda**. Untuk mencari kata khas tiap kelas dipakai **log-odds ratio** dengan *smoothing*:
`log((f_buzzer + a) / (N_buzzer + aV)) − log((f_normal + a) / (N_normal + aV))`. Nilai positif = khas buzzer, negatif = khas normal.
""")

code(r"""
def log_odds(counter_a, counter_b, alpha=1.0, min_freq=8, top=15):
    vocab = {w for w in set(counter_a) | set(counter_b) if counter_a[w] + counter_b[w] >= min_freq}
    na, nb, v = sum(counter_a.values()), sum(counter_b.values()), len(vocab)
    scores = {w: np.log((counter_a[w] + alpha) / (na + alpha * v)) - np.log((counter_b[w] + alpha) / (nb + alpha * v)) for w in vocab}
    ranked = sorted(scores.items(), key=lambda item: item[1])
    return ranked[-top:][::-1], ranked[:top]

khas_buzzer, khas_normal = log_odds(word_counts['buzzer'], word_counts['normal'])
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, items, label in [(axes[0], khas_buzzer, 'buzzer'), (axes[1], khas_normal, 'normal')]:
    words, scores = zip(*items)
    ax.barh(words[::-1], np.abs(scores[::-1]), color=COLORS[label]); ax.set_title(f'Kata paling khas {label} (|log-odds|)')
plt.tight_layout(); plt.show()
""")
analysis("kata")

md("""
### 3.8 Kata Tidak Baku (Slang dan Singkatan)
Media sosial Indonesia penuh singkatan (`yg`, `gak`, `bgt`). Kamus normalisasi di bawah disusun manual dari kata tidak baku yang paling
sering muncul di data ini, dan dipakai lagi di preprocessing.
""")

code(r"""
SLANG = {
    'yg': 'yang', 'ga': 'tidak', 'gak': 'tidak', 'gk': 'tidak', 'nggak': 'tidak', 'ngga': 'tidak', 'enggak': 'tidak', 'engga': 'tidak',
    'tdk': 'tidak', 'tak': 'tidak', 'g': 'tidak', 'aja': 'saja', 'aj': 'saja', 'doang': 'saja', 'udah': 'sudah', 'udh': 'sudah',
    'sdh': 'sudah', 'dah': 'sudah', 'bgt': 'banget', 'bngt': 'banget', 'krn': 'karena', 'karna': 'karena', 'dgn': 'dengan',
    'dg': 'dengan', 'utk': 'untuk', 'tp': 'tapi', 'tpi': 'tapi', 'jd': 'jadi', 'jdi': 'jadi', 'sm': 'sama', 'org': 'orang',
    'dr': 'dari', 'kalo': 'kalau', 'klo': 'kalau', 'kl': 'kalau', 'gimana': 'bagaimana', 'gmn': 'bagaimana', 'gw': 'saya',
    'gue': 'saya', 'gua': 'saya', 'aku': 'saya', 'sy': 'saya', 'lu': 'kamu', 'lo': 'kamu', 'loe': 'kamu', 'elu': 'kamu',
    'km': 'kamu', 'emang': 'memang', 'emg': 'memang', 'bener': 'benar', 'bnr': 'benar', 'blm': 'belum', 'lg': 'lagi',
    'pake': 'pakai', 'kyk': 'seperti', 'kayak': 'seperti', 'kek': 'seperti', 'spt': 'seperti', 'dlm': 'dalam', 'pd': 'pada',
    'jg': 'juga', 'skrg': 'sekarang', 'skrng': 'sekarang', 'mrk': 'mereka', 'kpd': 'kepada', 'sbg': 'sebagai', 'ttg': 'tentang',
    'smg': 'semoga', 'bnyk': 'banyak', 'byk': 'banyak', 'dpt': 'dapat', 'bkn': 'bukan', 'msh': 'masih', 'tetep': 'tetap',
    'ngerti': 'mengerti', 'liat': 'lihat', 'cuma': 'hanya', 'cuman': 'hanya', 'gitu': 'begitu', 'gini': 'begini', 'bs': 'bisa',
    'bisa2': 'bisa', 'trs': 'terus', 'trus': 'terus', 'sampe': 'sampai', 'ampe': 'sampai', 'mulu': 'melulu', 'ntar': 'nanti',
    'nnti': 'nanti', 'knp': 'kenapa', 'napa': 'kenapa', 'gpp': 'tidak apa apa', 'tau': 'tahu', 'pengen': 'ingin',
    'pingin': 'ingin', 'pgn': 'ingin', 'mksd': 'maksud', 'sllu': 'selalu', 'slalu': 'selalu', 'bpk': 'bapak', 'pres': 'presiden',
    'prabowo': 'prabowo', 'pemda': 'pemerintah daerah', 'rakyat2': 'rakyat', 'duit': 'uang', 'bacot': 'bacot', 'ane': 'saya',
    'nyari': 'cari', 'ngomong': 'bicara', 'omong': 'bicara', 'bilang': 'bilang', 'mending': 'lebih baik', 'kagak': 'tidak',
    'kaga': 'tidak', 'nda': 'tidak', 'ndak': 'tidak', 'wkwk': 'tertawa', 'wkwkwk': 'tertawa', 'haha': 'tertawa', 'hehe': 'tertawa',
}
NEGATIONS = {'tidak', 'bukan', 'jangan', 'belum', 'tanpa'}

all_tokens = [t for text in msg_lab['text'] for t in re.findall(r'[a-z0-9]+', DOMAIN_RE.sub(' ', text.lower()))]
total = len(all_tokens)
slang_hits = Counter(t for t in all_tokens if t in SLANG and SLANG[t] != t)
print(f'Total token: {total:,} | token tidak baku yang ada di kamus: {sum(slang_hits.values()):,} '
      f'({sum(slang_hits.values()) / total:.1%})')
display(pd.DataFrame(slang_hits.most_common(15), columns=['token', 'frekuensi']).assign(
    normal_menjadi=lambda d: d['token'].map(SLANG), porsi=lambda d: (d['frekuensi'] / total).map('{:.2%}'.format)).T)
""")
analysis("slang")

analysis("ringkasan_eda")

# ---------------------------------------------------------------------------------------------------------------------------
md("""
## 4. Text Preprocessing

Teks mentah media sosial tidak bisa langsung dipakai: banyak tautan, mention, emoji, huruf berulang, singkatan, dan imbuhan.

| Tahap | Yang dilakukan | Alasan |
|---|---|---|
| 1. Case folding | Huruf kecil semua | `Prabowo` dan `prabowo` dianggap sama |
| 2. Ekstraksi tagar | `#KawalPutusanMK` → token `tag_kawalputusanmk` | Tagar adalah penanda kampanye; disimpan utuh, tidak di-stem |
| 3. Cleaning | Buang tautan, `@user`, emoji, entitas HTML, angka, tanda baca; huruf berulang ≥3 dipendekkan (`mantappp` → `mantap`) | Mengurangi derau |
| 4. Tokenisasi | Pisah per spasi | Unit analisis = kata |
| 5. Normalisasi slang | Kamus `SLANG` (bagian 3.8) | `gak`, `ga`, `tdk` → `tidak` |
| 6. Stopword removal | NLTK Indonesia (758 kata) + tambahan, **kata negasi tetap disimpan** | Kata fungsi tidak membedakan kelas; negasi mengubah makna |
| 7. Stemming | Sastrawi (algoritma Nazief-Adriani) | `memuji`, `pujian`, `dipuji` → `puji` |
| 8. Filter panjang | Token < 3 huruf dibuang | Sisa potongan tidak bermakna |
""")

code(r"""
STOPWORDS = (set(nltk.corpus.stopwords.words('indonesian')) | {'user', 'nya', 'sih', 'deh', 'dong', 'kok', 'nih', 'tuh', 'lah', 'kah',
             'pun', 'ya', 'yah', 'ini', 'itu', 'amp', 'rt', 'via', 'tertawa'}) - NEGATIONS
stemmer = StemmerFactory().create_stemmer()

@lru_cache(maxsize=None)
def stem(token):
    return stemmer.stem(token)

URL_RE = re.compile(r'<url:[^>]+>|https?://\S+')
MENTION_RE = re.compile(r'@\w+')
EMOJI_RE = re.compile('[\U0001F000-\U0001FAFF☀-➿️‍]+')
HTML_RE = re.compile(r'&\w+;')
REPEAT_RE = re.compile(r'([a-z])\1{2,}')

def preprocess(text, trace=False):
    steps = {'0. asli': text}
    text = text.lower();                                                    steps['1. case folding'] = text
    tags = ['tag_' + t for t in HASHTAG_RE.findall(text)]
    text = HASHTAG_RE.sub(' ', text);                                       steps['2. ekstraksi tagar'] = f'{text}  | tagar={tags}'
    text = URL_RE.sub(' ', text); text = MENTION_RE.sub(' ', text); text = EMOJI_RE.sub(' ', text); text = HTML_RE.sub(' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text); text = REPEAT_RE.sub(r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip();                               steps['3. cleaning'] = text
    tokens = text.split();                                                  steps['4. tokenisasi'] = tokens
    tokens = ' '.join(SLANG.get(t, t) for t in tokens).split();             steps['5. normalisasi slang'] = tokens
    tokens = [t for t in tokens if t not in STOPWORDS];                     steps['6. stopword removal'] = tokens
    tokens = [stem(t) for t in tokens];                                     steps['7. stemming'] = tokens
    tokens = [t for t in tokens if len(t) >= 3 and t not in STOPWORDS];     steps['8. filter panjang'] = tokens + tags
    return steps if trace else tokens + tags

print('Jumlah stopword:', len(STOPWORDS), '| negasi dipertahankan:', sorted(NEGATIONS))
""")

md("### 4.1 Contoh Penerapan Tahap demi Tahap")

code(r"""
example = messages.loc[messages['text'].str.contains('#') & messages['text'].str.contains(r'\b(?:yg|gak|ga|udah|aja)\b', regex=True)
                       & messages['text'].str.len().between(80, 220), 'text'].iloc[0]
trace = preprocess(example, trace=True)
with pd.option_context('display.max_colwidth', 400):
    display(pd.DataFrame({'Tahap': list(trace), 'Hasil': [str(v) for v in trace.values()]}).set_index('Tahap'))
""")

md("### 4.2 Preprocessing Seluruh Pesan")

code(r"""
t0 = time.time()
messages['tokens'] = messages['text'].apply(preprocess)
messages['clean'] = messages['tokens'].str.join(' ')
print(f'Waktu preprocessing: {time.time() - t0:.1f} detik untuk {len(messages):,} pesan '
      f'({stem.cache_info().currsize:,} kata unik di-stem sekali saja berkat cache)')

raw_tokens = [t for text in messages['text'] for t in text.lower().split()]
clean_tokens = [t for tokens in messages['tokens'] for t in tokens]
stats = pd.DataFrame({'Sebelum': [len(raw_tokens), len(set(raw_tokens))], 'Sesudah': [len(clean_tokens), len(set(clean_tokens))]},
                     index=['Jumlah token', 'Ukuran kosakata'])
stats['Perubahan'] = (stats['Sesudah'] / stats['Sebelum'] - 1).map('{:+.1%}'.format)
display(stats)
print('Pesan yang kosong setelah preprocessing:', (messages['tokens'].str.len() == 0).sum())
display(messages.sample(6, random_state=SEED)[['label', 'text', 'clean']])
""")
analysis("preprocessing")

# ---------------------------------------------------------------------------------------------------------------------------
md("""
## 5. Representasi Teks

### 5.1 Dokumen per Akun
Label ada di tingkat **akun**, jadi semua pesan bersih satu akun digabung menjadi satu dokumen. Model nanti membaca dokumen ini.
""")

code(r"""
docs = messages.groupby('authorKey')['clean'].apply(lambda parts: ' '.join(p for p in parts if p))
accounts['doc'] = accounts['authorKey'].map(docs).fillna('')
accounts['doc_tokens'] = accounts['doc'].str.split().str.len()
print(accounts.groupby('split')['doc_tokens'].describe().round(1))
""")

md("""
### 5.2 Fitur Teks Buatan (Stilometri dan Kemiripan)
Selain kata, gaya menulis juga bisa membedakan buzzer. Fitur dihitung per akun dari teks mentah dan teks bersih:

| Fitur | Arti | Dugaan |
|---|---|---|
| `kemiripan_diri` | Rata-rata cosine similarity TF-IDF antar pesan akun itu sendiri | Buzzer mengulang narasi → tinggi |
| `keragaman_kata` | Type-token ratio (kata unik / total kata) | Buzzer → rendah |
| `tagar_per_pesan`, `porsi_tautan` | Rata-rata tagar, porsi pesan bertautan | Kampanye tagar → tinggi |
| `rata_kata`, `porsi_kapital`, `porsi_emoji`, `tanda_seru` | Gaya menulis | — |

Vektorizer untuk `kemiripan_diri` di-*fit* hanya pada pesan data latih supaya data uji tidak bocor.
""")

code(r"""
msg_vectorizer = TfidfVectorizer(min_df=2, sublinear_tf=True)
msg_vectorizer.fit(messages.loc[messages['split'] == 'latih', 'clean'])
msg_vectors = msg_vectorizer.transform(messages['clean'])

def self_similarity(rows):
    if len(rows) < 2:
        return np.nan
    sim = cosine_similarity(msg_vectors[rows])
    return sim[np.triu_indices(len(rows), k=1)].mean()

rows_by_account = messages.groupby('authorKey').indices
raw = messages.assign(
    n_tagar=messages['text'].str.count(r'#\w+'), ada_url=messages['text'].str.contains('<url:'),
    kapital=messages['text'].str.count(r'[A-Z]') / messages['text'].str.count(r'[A-Za-z]').clip(lower=1),
    emoji=messages['text'].str.contains(EMOJI_RE), seru=messages['text'].str.count('!'))
text_features = raw.groupby('authorKey').agg(tagar_per_pesan=('n_tagar', 'mean'), porsi_tautan=('ada_url', 'mean'),
                                              rata_kata=('n_kata', 'mean'), porsi_kapital=('kapital', 'mean'),
                                              porsi_emoji=('emoji', 'mean'), tanda_seru=('seru', 'mean'))
text_features['kemiripan_diri'] = pd.Series({key: self_similarity(rows) for key, rows in rows_by_account.items()})
tokens_by_account = messages.groupby('authorKey')['tokens'].sum()
text_features['keragaman_kata'] = tokens_by_account.apply(lambda t: len(set(t)) / len(t) if len(t) else np.nan)
TEXT_FEATURES = list(text_features.columns)
accounts = accounts.drop(columns=[c for c in TEXT_FEATURES if c in accounts]).merge(text_features, left_on='authorKey',
                                                                                     right_index=True, how='left')

main3 = accounts[accounts['label'].isin(['buzzer', 'normal', 'judol'])]
display(main3.groupby('label')[TEXT_FEATURES].median().round(3).T)
fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
for ax, column in zip(axes, ['kemiripan_diri', 'keragaman_kata']):
    sns.kdeplot(data=main3, x=column, hue='label', palette=COLORS, common_norm=False, fill=True, alpha=.25, ax=ax, cut=0)
    ax.set_title(column)
plt.tight_layout(); plt.show()
""")
analysis("fitur_teks")

md("""
### 5.3 TF-IDF
TF-IDF memberi bobot tinggi pada kata yang sering di satu dokumen tetapi jarang di dokumen lain:
`tfidf(t, d) = tf(t, d) × log((1 + N) / (1 + df(t))) + 1`. Dipakai unigram + bigram, `sublinear_tf` (log dari frekuensi), kata yang
muncul di < 2 akun dibuang. Di bagian pemodelan, TF-IDF di-*fit* ulang di setiap fold supaya tidak bocor.
""")

code(r"""
train_all = accounts[accounts['split'] == 'latih']
tfidf_demo = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)
X_demo = tfidf_demo.fit_transform(train_all['doc'])
vocab = tfidf_demo.get_feature_names_out()
print(f'Matriks TF-IDF data latih: {X_demo.shape[0]} akun × {X_demo.shape[1]:,} term '
      f'({sum(" " not in v for v in vocab):,} unigram, {sum(" " in v for v in vocab):,} bigram), '
      f'kepadatan {X_demo.nnz / np.prod(X_demo.shape):.2%}')
for label in ['buzzer', 'normal']:
    i = train_all.reset_index(drop=True).index[train_all['label'].reset_index(drop=True) == label][0]
    row = X_demo[i].toarray().ravel()
    top = row.argsort()[::-1][:8]
    print(f'Contoh akun {label}: term TF-IDF tertinggi =', ', '.join(f'{vocab[j]} ({row[j]:.2f})' for j in top))
""")


md("""
### 5.4 Word Embedding: Word2Vec dan FastText
TF-IDF menganggap setiap kata berdiri sendiri: `bagus` dan `mantap` sama jauhnya dengan `bagus` dan `korupsi`. **Word embedding**
mempelajari vektor kata dari konteks di sekitarnya, sehingga kata yang dipakai dalam konteks mirip punya vektor yang berdekatan.

| Embedding | Cara kerja | Kelebihan untuk data ini |
|---|---|---|
| **Word2Vec** (skip-gram, Mikolov dkk., 2013) | Jaringan saraf dangkal memprediksi kata di sekitar sebuah kata | Menangkap kedekatan makna dari korpus sendiri |
| **FastText** (Bojanowski dkk., 2017) | Seperti Word2Vec, tetapi kata dipecah menjadi n-gram huruf (3–5 huruf) | Kata salah ketik atau slang yang tidak pernah dilihat tetap punya vektor |

Keduanya dilatih **hanya dari pesan data latih** (setelah preprocessing), 100 dimensi. Vektor akun = rata-rata vektor semua kata
di pesan akun itu.
""")

code(r"""
from gensim.models import FastText, Word2Vec

sentences = [tokens for tokens in messages.loc[messages['split'] == 'latih', 'tokens'] if tokens]
W2V_PARAMS = dict(vector_size=100, window=5, min_count=2, sg=1, negative=10, epochs=20, seed=SEED, workers=1)
t0 = time.time()
w2v = Word2Vec(sentences, **W2V_PARAMS)
fasttext = FastText(sentences, min_n=3, max_n=5, **W2V_PARAMS)
print(f'Dilatih pada {len(sentences):,} pesan dalam {time.time() - t0:.0f} detik; kosakata Word2Vec {len(w2v.wv):,} kata')

probe = ['prabowo', 'judi', 'korupsi', 'pertamina', 'demo']
rows = []
for word in probe:
    for name, model in [('Word2Vec', w2v), ('FastText', fasttext)]:
        if word in model.wv:
            rows.append({'kata': word, 'embedding': name,
                         'kata terdekat': ', '.join(f'{w} ({s:.2f})' for w, s in model.wv.most_similar(word, topn=6))})
display(pd.DataFrame(rows).set_index(['kata', 'embedding']))
print('Kata yang tidak ada di kosakata (OOV), contoh salah ketik "prabowoo":')
print('  Word2Vec :', 'prabowoo' in w2v.wv, '-> tidak punya vektor')
print('  FastText :', ', '.join(f'{w} ({s:.2f})' for w, s in fasttext.wv.most_similar('prabowoo', topn=4)))
""")

code(r"""
def mean_word_vectors(model, tokens):
    vectors = [model.wv[t] for t in tokens if t in model.wv or isinstance(model, FastText)]
    return np.mean(vectors, axis=0) if vectors else np.zeros(model.vector_size, dtype=np.float32)

tokens_by_account = messages.groupby('authorKey')['tokens'].sum()
EMBEDDINGS = {}
for name, model in [('Word2Vec', w2v), ('FastText', fasttext)]:
    EMBEDDINGS[name] = pd.DataFrame(np.vstack([mean_word_vectors(model, t) for t in tokens_by_account]),
                                    index=tokens_by_account.index)
    print(f'{name}: matriks akun {EMBEDDINGS[name].shape}')
""")

md("""
### 5.5 Contextual Embedding: IndoBERT dan IndoBERTweet
Word2Vec dan FastText memberi **satu vektor per kata**, apa pun konteksnya. Model **Transformer** (BERT) memberi vektor yang
bergantung pada kalimat: `bisa` dalam "bisa ular" dan "bisa jadi" mendapat vektor berbeda. Dipakai dua model pralatih bahasa
Indonesia, tanpa *fine-tuning*, sebagai **feature extractor**:

| Model | Data pralatih | Alasan dipilih |
|---|---|---|
| **IndoBERT** `indobenchmark/indobert-base-p1` (Wilie dkk., 2020) | Indo4B: ±4 miliar kata berita, Wikipedia, media sosial, dll. | IndoBERT umum, baseline standar NLP Indonesia |
| **IndoBERTweet** `indolem/indobertweet-base-uncased` (Koto dkk., 2021) | 26 juta tweet berbahasa Indonesia | Domain sama dengan data (X/Twitter), memahami slang dan gaya tweet |

Cara membuat vektor: setiap pesan dimasukkan ke model (maks. 128 token), lalu diambil **rata-rata vektor token terakhir**
(*mean pooling*, 768 dimensi). Vektor akun = rata-rata vektor pesannya. Teks untuk BERT **tidak di-stem dan tidak dibuang
stopword-nya**, karena model ini membaca kalimat utuh. Untuk IndoBERTweet, mention dan tautan dinormalisasi menjadi `@USER`
dan `HTTPURL` sesuai cara model itu dilatih.

Proses ini butuh GPU atau beberapa menit CPU, jadi hasilnya **disimpan** di `data/embeddings/`. Jika file sudah ada, notebook
langsung memuatnya (tidak perlu `torch`/`transformers`); jika belum, notebook menghitungnya.
""")

code(r"""
from pathlib import Path

EMB_DIR = Path(DATA_DIR) / 'embeddings'
URL_ANY = re.compile(r'<url:[^>]+>|https?://\S+')

def text_for_indobert(text):
    return re.sub(r'\s+', ' ', MENTION_RE.sub(' ', URL_ANY.sub(' ', text))).strip().lower()

def text_for_indobertweet(text):
    return re.sub(r'\s+', ' ', MENTION_RE.sub('@USER', URL_ANY.sub('HTTPURL', text))).strip().lower()

TRANSFORMER_MODELS = {
    'IndoBERT': ('indobenchmark/indobert-base-p1', text_for_indobert),
    'IndoBERTweet': ('indolem/indobertweet-base-uncased', text_for_indobertweet),
}

def encode_messages(model_id, texts, batch_size=32, max_length=128):
    import os
    os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')
    warnings.filterwarnings('ignore', module='tqdm')
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    transformers.logging.set_verbosity_error()
    transformers.logging.disable_progress_bar()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    if device == 'cuda':
        model = model.half()
    order = np.argsort([len(t) for t in texts])          # urutkan panjang teks supaya padding per batch sedikit
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            index = order[start:start + batch_size]
            batch = tokenizer([texts[i] for i in index], padding=True, truncation=True, max_length=max_length,
                              return_tensors='pt').to(device)
            hidden = model(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1).to(hidden.dtype)
            out[index] = ((hidden * mask).sum(1) / mask.sum(1).clamp(min=1)).float().cpu().numpy()
    del model
    if device == 'cuda':
        torch.cuda.empty_cache()
    return out, device

for name, (model_id, prepare) in TRANSFORMER_MODELS.items():
    path = EMB_DIR / f'{name}.npz'
    if path.exists():
        saved = np.load(path, allow_pickle=False)
        frame = pd.DataFrame(saved['vectors'], index=saved['authorKey'])
        print(f'{name}: dimuat dari {path} {frame.shape}')
    else:
        t0 = time.time()
        vectors, device = encode_messages(model_id, [prepare(t) for t in messages['text']])
        frame = pd.DataFrame(vectors).groupby(messages['authorKey'].to_numpy()).mean()
        EMB_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, authorKey=frame.index.to_numpy().astype(str), vectors=frame.to_numpy(np.float32))
        print(f'{name}: {len(messages):,} pesan di-encode di {device} dalam {time.time() - t0:.0f} detik -> {path} {frame.shape}')
    EMBEDDINGS[name] = frame

sample = messages['text'].iloc[3]
print('\nContoh input IndoBERT     :', text_for_indobert(sample))
print('Contoh input IndoBERTweet :', text_for_indobertweet(sample))
""")

md("""
### 5.6 Visualisasi Embedding Akun (t-SNE)
Setiap representasi akun diproyeksikan ke 2 dimensi dengan t-SNE (TF-IDF diringkas dulu ke 100 dimensi dengan SVD). Jika buzzer
dan normal membentuk kelompok terpisah, representasi itu mudah dipakai model.
""")

code(r"""
from sklearn.decomposition import TruncatedSVD
from sklearn.manifold import TSNE

shown = accounts[accounts['label'].isin(['buzzer', 'normal', 'judol'])].reset_index(drop=True)
tfidf_matrix = TfidfVectorizer(min_df=2, sublinear_tf=True).fit_transform(shown['doc'])
views = {'TF-IDF (SVD 100)': TruncatedSVD(100, random_state=SEED).fit_transform(tfidf_matrix)}
views.update({name: EMBEDDINGS[name].reindex(shown['authorKey']).to_numpy() for name in EMBEDDINGS})

fig, axes = plt.subplots(1, len(views), figsize=(4.2 * len(views), 4.2))
for ax, (name, matrix) in zip(axes, views.items()):
    points = TSNE(n_components=2, perplexity=30, random_state=SEED, init='pca').fit_transform(StandardScaler().fit_transform(matrix))
    for label in ['normal', 'judol', 'buzzer']:
        mask = (shown['label'] == label).to_numpy()
        ax.scatter(points[mask, 0], points[mask, 1], s=7, alpha=.6, color=COLORS[label], label=label)
    ax.set_title(name); ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(markerscale=3)
plt.suptitle('Proyeksi t-SNE representasi akun', y=1.02)
plt.tight_layout(); plt.show()
""")
analysis("embedding")

# ---------------------------------------------------------------------------------------------------------------------------
md("""
## 6. Text Mining: Pola Isi Teks Buzzer

### 6.1 Term Paling Terkait dengan Label (Chi-Square)
Uji chi-square mengukur seberapa tidak independen kemunculan sebuah term dengan label. Skor tinggi = term itu membantu membedakan
buzzer dan normal. Arah ditentukan dari kelas yang lebih sering memakainya.
""")

code(r"""
binary_train = train_all[train_all['label'].isin(['buzzer', 'normal'])]
count_vec = CountVectorizer(ngram_range=(1, 2), min_df=5, binary=True)
X_count = count_vec.fit_transform(binary_train['doc'])
y_count = (binary_train['label'] == 'buzzer').to_numpy()
chi, p_value = chi2(X_count, y_count)
terms = count_vec.get_feature_names_out()
share_buzzer = np.asarray(X_count[y_count].mean(axis=0)).ravel()
share_normal = np.asarray(X_count[~y_count].mean(axis=0)).ravel()
chi_table = pd.DataFrame({'term': terms, 'chi2': chi, 'p': p_value, '% akun buzzer': share_buzzer * 100, '% akun normal': share_normal * 100})
chi_table['arah'] = np.where(share_buzzer > share_normal, 'buzzer', 'normal')
ranked = chi_table.sort_values('chi2', ascending=False)
print('20 term dengan chi-square tertinggi (semua arah):')
display(ranked.head(20).round({'chi2': 1, '% akun buzzer': 1, '% akun normal': 1}).assign(p=ranked['p'].head(20).map('{:.1e}'.format))
        .reset_index(drop=True))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, side in zip(axes, ['buzzer', 'normal']):
    part = ranked[ranked['arah'] == side].head(15).iloc[::-1]
    ax.barh(part['term'], part['chi2'], color=COLORS[side])
    ax.set_title(f'15 term chi-square tertinggi yang khas {side}'); ax.set_xlabel('chi2')
plt.tight_layout(); plt.show()
""")
analysis("chi2")

md("""
### 6.2 Topic Modeling (NMF) pada Pesan Buzzer
Non-negative Matrix Factorization memecah matriks TF-IDF pesan menjadi *k* topik: tiap topik adalah kumpulan kata yang sering muncul
bersama. Dipakai pada **pesan unik** milik akun buzzer data latih untuk melihat narasi apa saja yang dibawa.
""")

code(r"""
buzzer_msgs = messages[(messages['split'] == 'latih') & (messages['label'] == 'buzzer') & (messages['tokens'].str.len() >= 3)]
unique_msgs = buzzer_msgs.drop_duplicates('clean')
topic_vec = TfidfVectorizer(min_df=3, max_df=0.4, sublinear_tf=True, stop_words=sorted(NEGATIONS))   # negasi dibuang khusus untuk topik
X_topic = topic_vec.fit_transform(unique_msgs['clean'])
N_TOPICS = 8
nmf = NMF(n_components=N_TOPICS, random_state=SEED, init='nndsvd', max_iter=500)
W = nmf.fit_transform(X_topic)
topic_terms = topic_vec.get_feature_names_out()
dominant = W.argmax(axis=1)
rows = []
for k in range(N_TOPICS):
    words = [topic_terms[i] for i in nmf.components_[k].argsort()[::-1][:10]]
    members = unique_msgs.iloc[np.where(dominant == k)[0]]
    best = unique_msgs.iloc[W[:, k].argmax()]['text']
    rows.append({'topik': k + 1, 'kata kunci': ', '.join(words), 'pesan unik': len(members),
                 'akun': members['authorKey'].nunique(), 'contoh pesan': best[:140]})
print(f'{len(buzzer_msgs):,} pesan buzzer, {len(unique_msgs):,} unik, kosakata {X_topic.shape[1]:,}')
display(pd.DataFrame(rows).set_index('topik'))
""")
analysis("topik")

md("""
### 6.3 Narasi Kembar Lintas Akun
Teks bersih yang **sama persis** dan diposting oleh beberapa akun berbeda di data ini. Ini cara paling langsung melihat kampanye
*copy-paste*.
""")

code(r"""
long_msgs = messages[messages['tokens'].str.len() >= 4]
narratives = (long_msgs.groupby('clean')
              .agg(akun=('authorKey', 'nunique'), pesan=('authorKey', 'size'),
                   label=('label', lambda s: ', '.join(f'{k}:{v}' for k, v in s.fillna('A≠B').value_counts().items())),
                   contoh=('text', 'first'))
              .query('akun >= 3').sort_values(['akun', 'pesan'], ascending=False))
print(f'{len(narratives):,} narasi dipakai oleh >= 3 akun berbeda; total {narratives["pesan"].sum():,} pesan')
display(narratives.head(12).assign(contoh=lambda d: d['contoh'].str[:120]).reset_index(drop=True))

in_narrative = long_msgs['clean'].isin(narratives.index)
display(long_msgs.assign(narasi_kembar=in_narrative).groupby('label')['narasi_kembar'].mean().reindex(LABELS).round(3)
        .to_frame('porsi pesan yang termasuk narasi kembar'))
""")
analysis("narasi")

# ---------------------------------------------------------------------------------------------------------------------------
md("""
## 7. Pemodelan: Klasifikasi Buzzer vs Normal

### 7.1 Data Latih dan Data Uji
* **Latih:** akun `latih` berlabel `buzzer`/`normal`.
* **Uji:** akun `uji_gold` yang dinilai sama oleh A dan B (`buzzer`/`normal`). Akun ini **tidak pernah** dilihat selama pelatihan,
  pemilihan model, maupun pemilihan ambang.

Validasi silang di data latih memakai **StratifiedGroupKFold per komunitas jaringan**: akun dari satu komunitas tidak boleh terpisah
antara fold latih dan fold validasi, supaya model tidak "menghafal" kampanye yang sama.
""")

code(r"""
train = accounts[(accounts['split'] == 'latih') & accounts['label'].isin(['buzzer', 'normal'])].reset_index(drop=True)
test = accounts[(accounts['split'] == 'uji_gold') & accounts['label'].isin(['buzzer', 'normal'])].reset_index(drop=True)
y_train = (train['label'] == 'buzzer').astype(int).to_numpy()
y_test = (test['label'] == 'buzzer').astype(int).to_numpy()
groups = np.where(train['community_id'].fillna('') != '', train['community_id'].fillna(''), train['authorKey'])
print(f'Latih: {len(train)} akun ({y_train.sum()} buzzer, {y_train.mean():.1%}) | {len(set(groups))} grup komunitas')
print(f'Uji  : {len(test)} akun ({y_test.sum()} buzzer, {y_test.mean():.1%})')
""")

md("""
### 7.2 Kandidat Model

| Model | Input | Alasan |
|---|---|---|
| M1 TF-IDF + Complement Naive Bayes | Teks | Baseline klasik text mining, cocok untuk data teks kecil |
| M2 TF-IDF + Logistic Regression | Teks | Model linear kuat untuk TF-IDF, bisa diinterpretasi |
| M3 TF-IDF + fitur teks + Logistic | Teks + stilometri (5.2) | Menambah kemiripan antarpesan dan gaya menulis |
| M4 Fitur perilaku & jaringan + Logistic | Non-teks | Pembanding: seberapa jauh tanpa membaca teks |
| M5 Gabungan semua + Logistic | Teks + fitur teks + perilaku | Model akhir yang diharapkan |

Fitur numerik: nilai kosong diisi median (+ penanda kosong), lalu transformasi `sign(x)·log(1+|x|)` untuk mengecilkan pencilan, lalu
standarisasi. `class_weight='balanced'` dipakai karena kelas tidak seimbang.
""")

code(r"""
BEHAVIOUR = ['messages', 'threads', 'active_span_days', 'max_burst_5min', 'median_gap_seconds', 'gap_variation', 'hour_entropy',
             'duplicate_ratio', 'reply_ratio', 'url_ratio', 'gambling_lexicon_ratio', 'off_thread_ratio', 'min_account_age_days',
             'coord_share', 'judol_share', 'toxic_share', 'sara_share', 'followers', 'following', 'follow_ratio', 'posts_count',
             'posts_per_day', 'account_age_days', 'is_verified', 'has_default_avatar', 'has_bio', 'bio_length', 'bio_has_url',
             'handle_digit_ratio', 'handle_trailing_digits', 'brand_like_name', 'top_thread_share', 'timed_replies',
             'median_reply_seconds', 'fast_reply_share', 'longest_silence_days', 'burst_after_silence', 'co_thread_partners',
             'co_thread_max_shared', 'co_text_partners', 'co_text_max_shared', 'co_tag_partners', 'co_tag_max_shared',
             'co_url_partners', 'co_url_max_shared', 'community_size', 'community_same_week_share',
             'community_default_avatar_share', 'community_median_followers']
for frame in (train, test):
    for column in ['co_thread_partners', 'co_thread_max_shared', 'co_text_partners', 'co_text_max_shared', 'co_tag_partners',
                   'co_tag_max_shared', 'co_url_partners', 'co_url_max_shared', 'community_size']:
        frame[column] = frame[column].fillna(0)   # tidak punya pasangan jaringan = nol, bukan data hilang

def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))

def numeric(columns):
    return make_pipeline(SimpleImputer(strategy='median', add_indicator=True), FunctionTransformer(signed_log, feature_names_out='one-to-one'),
                         StandardScaler())

def tfidf():
    return TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True)

def logistic(C=1.0):
    return LogisticRegression(C=C, class_weight='balanced', max_iter=5000, random_state=SEED)

MODELS = {
    'M1 TF-IDF + NaiveBayes': Pipeline([('fitur', ColumnTransformer([('tfidf', tfidf(), 'doc')])), ('model', ComplementNB(alpha=0.5))]),
    'M2 TF-IDF + Logistic': Pipeline([('fitur', ColumnTransformer([('tfidf', tfidf(), 'doc')])), ('model', logistic(4.0))]),
    'M3 TF-IDF + fitur teks + Logistic': Pipeline([('fitur', ColumnTransformer([('tfidf', tfidf(), 'doc'),
                                                                               ('teks', numeric(TEXT_FEATURES), TEXT_FEATURES)])),
                                                   ('model', logistic(1.0))]),
    'M4 Perilaku & jaringan + Logistic': Pipeline([('fitur', ColumnTransformer([('perilaku', numeric(BEHAVIOUR), BEHAVIOUR)])),
                                                   ('model', logistic(0.3))]),
    'M5 Gabungan + Logistic': Pipeline([('fitur', ColumnTransformer([('tfidf', tfidf(), 'doc'),
                                                                     ('teks', numeric(TEXT_FEATURES), TEXT_FEATURES),
                                                                     ('perilaku', numeric(BEHAVIOUR), BEHAVIOUR)])),
                                        ('model', logistic(0.3))]),
}
print(len(BEHAVIOUR), 'fitur perilaku,', len(TEXT_FEATURES), 'fitur teks buatan')
""")

md("""
### 7.3 Validasi Silang di Data Latih
Metrik utama **PR-AUC** (*average precision*): cocok untuk kelas tidak seimbang dan untuk tujuan "mengurutkan akun yang paling perlu
dicek". Pembanding acak untuk PR-AUC = porsi buzzer. Satu hyperparameter tiap model di-*tuning* dengan validasi silang yang
sama, dan ambang keputusan dipilih dari F1 terbaik pada prediksi validasi silang. Semua pemilihan memakai data latih saja.
""")

code(r"""
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)

def best_threshold(y, score):
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return thresholds[int(np.argmax(f1[:-1]))]

def metrics(y, score, threshold):
    predicted = (score >= threshold).astype(int)
    return {'PR-AUC': average_precision_score(y, score), 'ROC-AUC': roc_auc_score(y, score), 'F1': f1_score(y, predicted),
            'Presisi': precision_score(y, predicted, zero_division=0), 'Recall': recall_score(y, predicted)}

# Tuning satu hyperparameter per model (kekuatan regularisasi C untuk Logistic, alpha untuk Naive Bayes) dengan validasi silang
GRID = {'model__C': [0.1, 0.3, 1.0, 3.0, 10.0], 'model__alpha': [0.1, 0.3, 1.0]}
cv_rows, oof_scores, thresholds, tuning = [], {}, {}, []
for name, model in MODELS.items():
    key = 'model__alpha' if isinstance(model.named_steps['model'], ComplementNB) else 'model__C'
    best = None
    for value in GRID[key]:
        model.set_params(**{key: value})
        oof = cross_val_predict(model, train, y_train, groups=groups, cv=cv, method='predict_proba')[:, 1]
        score = average_precision_score(y_train, oof)
        tuning.append({'Model': name, 'parameter': f'{key.split("__")[1]}={value}', 'PR-AUC': score})
        if best is None or score > best[0]:
            best = (score, value, oof)
    model.set_params(**{key: best[1]})
    oof_scores[name], thresholds[name] = best[2], best_threshold(y_train, best[2])
    cv_rows.append({'Model': name, 'Parameter': f'{key.split("__")[1]}={best[1]}', **metrics(y_train, best[2], thresholds[name]),
                    'Ambang': thresholds[name]})
print('Hasil tuning (PR-AUC validasi silang):')
grid_table = pd.DataFrame(tuning).pivot(index='Model', columns='parameter', values='PR-AUC')
grid_table = grid_table[[f'{k.split("__")[1]}={v}' for k in GRID for v in GRID[k]]]
display(grid_table.map(lambda v: '' if pd.isna(v) else f'{v:.3f}'))
rule = train['coord_share'].fillna(0).to_numpy()
cv_rows.append({'Model': 'Aturan: coord_share', 'Parameter': '-', **metrics(y_train, rule, best_threshold(y_train, rule)),
                'Ambang': np.nan})
cv_table = pd.DataFrame(cv_rows).set_index('Model').round(3)
print(f'Pembanding acak PR-AUC = {y_train.mean():.3f}')
display(cv_table)
CHOSEN = cv_table.drop(index='Aturan: coord_share')['PR-AUC'].idxmax()
print('Model terpilih (PR-AUC validasi silang tertinggi):', CHOSEN)
""")
analysis("cv")

md("""
### 7.4 Evaluasi Akhir pada Data Uji Gold
Semua model dilatih ulang pada seluruh data latih, lalu diuji **sekali** pada data uji gold dengan ambang dari validasi silang.
""")

code(r"""
test_rows, test_scores, fitted = [], {}, {}
for name, model in MODELS.items():
    fitted[name] = model.fit(train, y_train)
    test_scores[name] = fitted[name].predict_proba(test)[:, 1]
    test_rows.append({'Model': name, **metrics(y_test, test_scores[name], thresholds[name])})
rule_test = test['coord_share'].fillna(0).to_numpy()
test_rows.append({'Model': 'Aturan: coord_share', **metrics(y_test, rule_test, best_threshold(y_train, rule))})
test_table = pd.DataFrame(test_rows).set_index('Model').round(3)
print(f'Pembanding acak PR-AUC (porsi buzzer di uji) = {y_test.mean():.3f}')
display(test_table)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, score in test_scores.items():
    precision, recall, _ = precision_recall_curve(y_test, score)
    axes[0].plot(recall, precision, label=f'{name} ({average_precision_score(y_test, score):.2f})',
                 lw=2.5 if name == CHOSEN else 1.2)
axes[0].axhline(y_test.mean(), color='grey', ls='--', label=f'acak ({y_test.mean():.2f})')
axes[0].set_xlabel('Recall'); axes[0].set_ylabel('Presisi'); axes[0].set_title('Kurva Precision-Recall di data uji gold')
axes[0].legend(fontsize=8, loc='lower left')
predicted = (test_scores[CHOSEN] >= thresholds[CHOSEN]).astype(int)
ConfusionMatrixDisplay(confusion_matrix(y_test, predicted), display_labels=['normal', 'buzzer']).plot(ax=axes[1], cmap='Blues', colorbar=False)
axes[1].set_title(f'Confusion matrix: {CHOSEN}\n(ambang {thresholds[CHOSEN]:.2f})'); axes[1].grid(False)
plt.tight_layout(); plt.show()
""")
analysis("uji")

md("""
### 7.5 Ketahanan terhadap Penilai
Label uji memakai akun yang disepakati A dan B. Di bawah ini model terpilih dievaluasi juga dengan label A saja dan label B saja
(semua akun yang diberi `buzzer`/`normal` oleh penilai itu), untuk melihat seberapa jauh hasil bergantung pada siapa yang menilai.
""")

code(r"""
gold_all = accounts[accounts['split'] == 'uji_gold'].reset_index(drop=True)
for column in ['co_thread_partners', 'co_thread_max_shared', 'co_text_partners', 'co_text_max_shared', 'co_tag_partners',
               'co_tag_max_shared', 'co_url_partners', 'co_url_max_shared', 'community_size']:
    gold_all[column] = gold_all[column].fillna(0)
gold_score = fitted[CHOSEN].predict_proba(gold_all)[:, 1]
rows = []
for name, column in [('A = B (utama)', 'label'), ('Penilai A saja', 'label_A'), ('Penilai B saja', 'label_B')]:
    mask = gold_all[column].isin(['buzzer', 'normal']).to_numpy()
    y = (gold_all.loc[mask, column] == 'buzzer').astype(int).to_numpy()
    rows.append({'Label acuan': name, 'akun': int(mask.sum()), 'buzzer': int(y.sum()), 'acak': y.mean(),
                 **metrics(y, gold_score[mask], thresholds[CHOSEN])})
display(pd.DataFrame(rows).set_index('Label acuan').round(3))
""")
analysis("ketahanan")

md("""
### 7.6 Perbandingan Embedding × Model Klasifikasi
Setiap representasi teks dari bagian 5 dipasangkan dengan lima algoritma klasifikasi. Semuanya memakai **teks saja** (tanpa fitur
perilaku), validasi silang yang sama (per komunitas), dan diuji sekali di data uji gold.

| Algoritma | Catatan |
|---|---|
| Logistic Regression | Linear, `class_weight='balanced'` |
| SVM linear | Margin maksimum; skor dari `decision_function` |
| Random Forest | 500 pohon, non-linear, tahan terhadap fitur yang tidak berguna |
| MLP | Jaringan saraf 1 lapis tersembunyi (128 neuron), *early stopping* |
| kNN (cosine) | 15 tetangga terdekat dengan jarak cosine; menguji apakah akun yang mirip memang berlabel sama |

Embedding padat (Word2Vec, FastText, IndoBERT, IndoBERTweet) distandarisasi dulu (kecuali untuk kNN dan Random Forest).
TF-IDF memakai pengaturan yang sama dengan M2.
""")

code(r"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC

def classifiers():
    return {
        'Logistic Regression': (LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000, random_state=SEED), True),
        'SVM linear': (LinearSVC(C=0.1, class_weight='balanced', max_iter=20000, random_state=SEED), True),
        'Random Forest': (RandomForestClassifier(n_estimators=500, min_samples_leaf=2, class_weight='balanced_subsample',
                                                 n_jobs=-1, random_state=SEED), False),
        'MLP': (MLPClassifier(hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True, max_iter=500, random_state=SEED), True),
        'kNN (cosine)': (KNeighborsClassifier(n_neighbors=15, metric='cosine', weights='distance'), False),
    }

def representation(name, frame):
    if name == 'TF-IDF':
        return frame['doc'].to_numpy()
    return EMBEDDINGS[name].reindex(frame['authorKey']).fillna(0).to_numpy()

def build(name, classifier, scale):
    if name == 'TF-IDF':
        return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True),
                             LogisticRegression(C=10.0, class_weight='balanced', max_iter=5000, random_state=SEED)
                             if isinstance(classifier, LogisticRegression) else classifier)
    return make_pipeline(StandardScaler(), classifier) if scale else make_pipeline(classifier)

def scores_of(model, x):
    return model.decision_function(x) if not hasattr(model, 'predict_proba') else model.predict_proba(x)[:, 1]

grid_rows, grid_scores, grid_oof = [], {}, {}
t0 = time.time()
for emb in ['TF-IDF', 'Word2Vec', 'FastText', 'IndoBERT', 'IndoBERTweet']:
    x_train, x_test = representation(emb, train), representation(emb, test)
    for clf_name, (classifier, scale) in classifiers().items():
        model = build(emb, classifier, scale)
        method = 'predict_proba' if hasattr(model, 'predict_proba') else 'decision_function'
        oof = cross_val_predict(model, x_train, y_train, groups=groups, cv=cv, method=method)
        oof = oof[:, 1] if oof.ndim == 2 else oof
        threshold = best_threshold(y_train, oof)
        model.fit(x_train, y_train)
        score = scores_of(model, x_test)
        grid_scores[(emb, clf_name)] = score
        grid_oof[(emb, clf_name)] = oof
        cv_m, test_m = metrics(y_train, oof, threshold), metrics(y_test, score, threshold)
        grid_rows.append({'Embedding': emb, 'Model': clf_name, 'PR-AUC CV': cv_m['PR-AUC'], 'PR-AUC uji': test_m['PR-AUC'],
                          'ROC-AUC uji': test_m['ROC-AUC'], 'F1 uji': test_m['F1'], 'Presisi uji': test_m['Presisi'],
                          'Recall uji': test_m['Recall']})
grid = pd.DataFrame(grid_rows)
print(f'{len(grid)} kombinasi selesai dalam {time.time() - t0:.0f} detik')

EMB_ORDER = ['TF-IDF', 'Word2Vec', 'FastText', 'IndoBERT', 'IndoBERTweet']
fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for ax, column in zip(axes, ['PR-AUC CV', 'PR-AUC uji']):
    heat = grid.pivot(index='Embedding', columns='Model', values=column).reindex(EMB_ORDER)[list(classifiers())]
    sns.heatmap(heat, annot=True, fmt='.3f', cmap='YlGn', vmin=0.6, vmax=0.95, ax=ax, cbar=False)
    ax.set_title(f'{column} (acak: {y_train.mean() if "CV" in column else y_test.mean():.3f})'); ax.set_xlabel(''); ax.set_ylabel('')
plt.tight_layout(); plt.show()

display(grid.sort_values('PR-AUC CV', ascending=False).head(10).round(3).reset_index(drop=True))
BEST_GRID = grid.loc[grid['PR-AUC CV'].idxmax()]
print(f"Kombinasi terbaik menurut validasi silang: {BEST_GRID['Embedding']} + {BEST_GRID['Model']} "
      f"(CV {BEST_GRID['PR-AUC CV']:.3f}, uji {BEST_GRID['PR-AUC uji']:.3f})")
""")

code(r"""
best_per_embedding = grid.loc[grid.groupby('Embedding')['PR-AUC CV'].idxmax()].set_index('Embedding').reindex(EMB_ORDER)
ax = best_per_embedding[['PR-AUC CV', 'PR-AUC uji']].plot.bar(figsize=(10, 4), color=['#9ecae1', '#08519c'], rot=0)
ax.axhline(y_test.mean(), color='grey', ls='--', lw=1, label=f'acak uji ({y_test.mean():.2f})')
for container in ax.containers:
    ax.bar_label(container, fmt='%.3f', fontsize=8)
ax.set_ylim(0, 1.05); ax.set_ylabel('PR-AUC'); ax.legend(loc='lower right')
ax.set_title('Model terbaik (menurut CV) untuk tiap embedding')
plt.tight_layout(); plt.show()
display(best_per_embedding[['Model', 'PR-AUC CV', 'PR-AUC uji', 'F1 uji']].round(3))
""")
analysis("grid")

md("""
### 7.7 Embedding Terbaik + Fitur Teks + Perilaku
Embedding Transformer terbaik (menurut validasi silang di 7.6) digabung dengan fitur teks buatan dan fitur perilaku, lalu
Logistic Regression dengan C yang di-*tuning* seperti di 7.3. Ini menguji apakah embedding kontekstual menambah sesuatu di atas
model gabungan M5.
""")

code(r"""
best_transformer = grid[grid['Embedding'].isin(['IndoBERT', 'IndoBERTweet'])].groupby('Embedding')['PR-AUC CV'].max().idxmax()
emb_columns = [f'{best_transformer}_{i}' for i in range(EMBEDDINGS[best_transformer].shape[1])]

def with_embedding(frame):
    vectors = EMBEDDINGS[best_transformer].reindex(frame['authorKey']).fillna(0).to_numpy()
    return pd.concat([frame.reset_index(drop=True), pd.DataFrame(vectors, columns=emb_columns)], axis=1)

train_e, test_e = with_embedding(train), with_embedding(test)
m6 = Pipeline([('fitur', ColumnTransformer([('emb', StandardScaler(), emb_columns),
                                            ('teks', numeric(TEXT_FEATURES), TEXT_FEATURES),
                                            ('perilaku', numeric(BEHAVIOUR), BEHAVIOUR)])),
               ('model', logistic())])
best = None
for value in GRID['model__C']:
    m6.set_params(model__C=value)
    oof = cross_val_predict(m6, train_e, y_train, groups=groups, cv=cv, method='predict_proba')[:, 1]
    if best is None or average_precision_score(y_train, oof) > best[0]:
        best = (average_precision_score(y_train, oof), value, oof)
m6.set_params(model__C=best[1]).fit(train_e, y_train)
M6_NAME = f'M6 {best_transformer} + fitur teks + perilaku + Logistic'
m6_threshold = best_threshold(y_train, best[2])
m6_test = m6.predict_proba(test_e)[:, 1]
cv_table.loc[M6_NAME] = {'Parameter': f'C={best[1]}', **metrics(y_train, best[2], m6_threshold), 'Ambang': m6_threshold}
test_table.loc[M6_NAME] = metrics(y_test, m6_test, m6_threshold)
test_scores[M6_NAME], oof_scores[M6_NAME] = m6_test, best[2]
display(pd.DataFrame({'PR-AUC CV': cv_table['PR-AUC'], 'PR-AUC uji': test_table['PR-AUC'], 'F1 uji': test_table['F1']})
        .drop(index='Aturan: coord_share').astype(float).round(3))
""")
analysis("m6")

md("""
### 7.8 Fine-tuning IndoBERTweet
Di 7.5–7.7 BERT hanya dipakai sebagai *feature extractor* (bobotnya tetap). **Fine-tuning** melatih ulang bobot BERT untuk tugas
ini, sehingga model bisa belajar sendiri gaya bahasa mana yang menandakan buzzer.

| Pilihan | Nilai | Alasan |
|---|---|---|
| Model | `indolem/indobertweet-base-uncased` | Embedding Transformer terbaik menurut validasi silang di 7.6 |
| Unit latih | **Pesan**; label akun diturunkan ke setiap pesannya, maks. 30 pesan per akun | 619 akun terlalu sedikit untuk BERT; ±6.700 pesan per fold cukup. Batas 30 mencegah akun sangat aktif mendominasi |
| Skor akun | Rata-rata peluang buzzer semua pesan akun | Sama seperti embedding: akun dinilai dari keseluruhan pesannya |
| Lapisan dilatih | 4 lapisan encoder teratas + classifier (8 lapisan bawah dibekukan) | GPU hanya 4 GB. *Partial fine-tuning* juga mengurangi overfitting pada data kecil |
| Optimisasi | AdamW, lr 5e-5, 3 epoch, warmup 10%, batch 16, panjang 128 token, mixed precision, bobot kelas seimbang | Pengaturan umum fine-tuning BERT |
| Evaluasi | Validasi silang 5 fold **yang sama** dengan model lain + uji gold (model dilatih ulang pada seluruh data latih) | Hasil bisa dibandingkan langsung |

Satu kali pelatihan butuh ±26 menit di GTX 1650, jadi hasil setiap fold disimpan di `data/finetune/` dan dimuat ulang bila ada.
""")

code(FINETUNE_CODE)
analysis("finetune")

md("""
### 7.9 Ensemble
Tiga model dari keluarga berbeda digabung dengan **rata-rata peringkat** skornya (peringkat dinormalkan ke 0–1, jadi skala skor tiap
model tidak berpengaruh). Komponennya ditentukan sebelum melihat hasil: model teks klasik terbaik (M3), embedding + perilaku (M6),
dan BERT fine-tuned.
""")

code(r"""
from scipy.stats import rankdata

ENSEMBLE = 'Ensemble (M3 + M6 + IndoBERTweet fine-tuned)'
members = ['M3 TF-IDF + fitur teks + Logistic', M6_NAME, 'IndoBERTweet fine-tuned']
rank_mean = lambda scores: np.mean([rankdata(s) / len(s) for s in scores], axis=0)
ens_oof = rank_mean([oof_scores[m] for m in members])
ens_test = rank_mean([test_scores[m] for m in members])
threshold = best_threshold(y_train, ens_oof)
cv_table.loc[ENSEMBLE] = {'Parameter': 'rata-rata peringkat', **metrics(y_train, ens_oof, threshold), 'Ambang': threshold}
test_table.loc[ENSEMBLE] = metrics(y_test, ens_test, threshold)
test_scores[ENSEMBLE], oof_scores[ENSEMBLE] = ens_test, ens_oof
print('Korelasi peringkat skor uji antar komponen (Spearman):')
display(pd.DataFrame({m: test_scores[m] for m in members}).corr(method='spearman').round(2))
display(pd.DataFrame({'PR-AUC CV': cv_table['PR-AUC'], 'PR-AUC uji': test_table['PR-AUC'], 'F1 uji': test_table['F1']})
        .loc[members + [ENSEMBLE]].astype(float).round(3))
""")
analysis("ensemble")

md("""
### 7.10 Seberapa Pasti Perbedaannya? (Bootstrap)
Data uji hanya 89 akun, jadi selisih PR-AUC bisa kebetulan. Dengan **bootstrap** (2.000 kali mengambil ulang 89 akun uji secara acak
dengan pengembalian) dihitung selang kepercayaan 95% PR-AUC tiap model, dan seberapa sering model itu mengalahkan model terpilih
(M4) pada sampel ulang yang sama.
""")

code(r"""
candidates = {
    CHOSEN: test_scores[CHOSEN],
    'M2 TF-IDF + Logistic': test_scores['M2 TF-IDF + Logistic'],
    'M3 TF-IDF + fitur teks + Logistic': test_scores['M3 TF-IDF + fitur teks + Logistic'],
    f"{BEST_GRID['Embedding']} + {BEST_GRID['Model']} (terbaik CV di 7.6)": grid_scores[(BEST_GRID['Embedding'], BEST_GRID['Model'])],
    'IndoBERT + MLP': grid_scores[('IndoBERT', 'MLP')],
    'IndoBERTweet + Random Forest': grid_scores[('IndoBERTweet', 'Random Forest')],
    M6_NAME: test_scores[M6_NAME],
    'IndoBERTweet fine-tuned': test_scores['IndoBERTweet fine-tuned'],
    ENSEMBLE: test_scores[ENSEMBLE],
}
rng = np.random.default_rng(SEED)
samples = []
while len(samples) < 2000:
    index = rng.integers(0, len(y_test), len(y_test))
    if 0 < y_test[index].sum() < len(index):
        samples.append(index)
boot = {name: np.array([average_precision_score(y_test[i], score[i]) for i in samples]) for name, score in candidates.items()}
rows = []
for name, values in boot.items():
    rows.append({'Model': name, 'PR-AUC uji': average_precision_score(y_test, candidates[name]),
                 'CI 95% bawah': np.percentile(values, 2.5), 'CI 95% atas': np.percentile(values, 97.5),
                 f'% menang vs M4': np.nan if name == CHOSEN else (values > boot[CHOSEN]).mean() * 100})
boot_table = pd.DataFrame(rows).set_index('Model').round(3)
display(boot_table)

fig, ax = plt.subplots(figsize=(10, 4))
order = boot_table.sort_values('PR-AUC uji').index
ax.errorbar(boot_table.loc[order, 'PR-AUC uji'], range(len(order)),
            xerr=[boot_table.loc[order, 'PR-AUC uji'] - boot_table.loc[order, 'CI 95% bawah'],
                  boot_table.loc[order, 'CI 95% atas'] - boot_table.loc[order, 'PR-AUC uji']], fmt='o', capsize=4, color='#08519c')
ax.set_yticks(range(len(order))); ax.set_yticklabels(order)
ax.axvline(y_test.mean(), color='grey', ls='--', lw=1, label='acak'); ax.legend()
ax.set_xlabel('PR-AUC di data uji gold (selang 95% bootstrap)'); ax.set_title('Ketidakpastian PR-AUC di data uji')
plt.tight_layout(); plt.show()
""")
analysis("bootstrap")

# ---------------------------------------------------------------------------------------------------------------------------
md("""
## 8. Interpretasi Model
Koefisien Logistic Regression model gabungan (M5) setelah standarisasi: positif = mendorong ke buzzer, negatif = ke normal. Untuk TF-IDF,
koefisien per term.
""")

code(r"""
interpret = fitted['M5 Gabungan + Logistic']
names = interpret.named_steps['fitur'].get_feature_names_out()
coef = pd.Series(interpret.named_steps['model'].coef_[0], index=names)
is_term = coef.index.str.startswith('tfidf__')
coef.index = coef.index.str.replace(r'^(tfidf|teks|perilaku)__', '', regex=True)
fig, axes = plt.subplots(1, 2, figsize=(15, 6))
for ax, part, title in [(axes[0], coef[is_term], 'Term TF-IDF'), (axes[1], coef[~is_term], 'Fitur teks buatan & perilaku')]:
    top = pd.concat([part.nlargest(12), part.nsmallest(12)]).sort_values()
    ax.barh(top.index, top.values, color=np.where(top.values > 0, COLORS['buzzer'], COLORS['normal']))
    ax.set_title(f'{title}: koefisien terbesar (merah = buzzer)'); ax.axvline(0, color='black', lw=.8)
plt.tight_layout(); plt.show()
""")
analysis("interpretasi")

md("""
## 9. Analisis Kesalahan
Akun uji yang salah diprediksi model terpilih, dengan tiga pesan pertamanya.
""")

code(r"""
result = test.assign(skor=test_scores[CHOSEN], prediksi=np.where(test_scores[CHOSEN] >= thresholds[CHOSEN], 'buzzer', 'normal'))
first_texts = messages.groupby('authorKey')['text'].apply(lambda s: ' ‖ '.join(t[:90] for t in s.head(3)))
for kind, frame in [('False positive (normal diprediksi buzzer)', result[(result['label'] == 'normal') & (result['prediksi'] == 'buzzer')]),
                    ('False negative (buzzer diprediksi normal)', result[(result['label'] == 'buzzer') & (result['prediksi'] == 'normal')])]:
    print(f'{kind}: {len(frame)} akun')
    display(frame.sort_values('skor', ascending=kind.startswith('False neg'))
            .assign(pesan=lambda d: d['authorKey'].map(first_texts))[['skor', 'coord_share', 'kemiripan_diri', 'pesan']].head(6)
            .round(3).reset_index(drop=True))
""")
analysis("kesalahan")

# ---------------------------------------------------------------------------------------------------------------------------
analysis("kesimpulan")

code(r"""
# Semua kandidat (M1-M6, fine-tuned, ensemble, dan 25 kombinasi embedding x model) diurutkan menurut validasi silang; uji gold hanya dilaporkan
everything = pd.concat([
    pd.DataFrame({'PR-AUC CV': cv_table['PR-AUC'], 'PR-AUC uji': test_table['PR-AUC'], 'F1 uji': test_table['F1']})
    .drop(index='Aturan: coord_share').astype(float),
    grid.assign(nama=grid['Embedding'] + ' + ' + grid['Model']).set_index('nama')[['PR-AUC CV', 'PR-AUC uji', 'F1 uji']],
])
print(f'{len(everything)} kandidat; 10 teratas menurut PR-AUC validasi silang:')
display(everything.sort_values('PR-AUC CV', ascending=False).head(10).round(3))
""")

code(r"""
# Ringkasan angka akhir (dipakai di kesimpulan)
final = test_table.loc[CHOSEN]
print(f'Model terpilih            : {CHOSEN}')
print(f'PR-AUC uji gold           : {final["PR-AUC"]:.3f} (acak {y_test.mean():.3f})')
print(f'ROC-AUC uji gold          : {final["ROC-AUC"]:.3f}')
print(f'F1 / presisi / recall     : {final["F1"]:.3f} / {final["Presisi"]:.3f} / {final["Recall"]:.3f}')
print(f'Kappa penilai A-B (gold)  : {kappa:.3f}')
""")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-run", action="store_true")
    args = parser.parse_args()
    nb = nbformat.v4.new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    if not args.no_run:
        start = time.time()
        NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        print(f"executed in {time.time() - start:.0f} s")
    nbformat.write(nb, NOTEBOOK)
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
    print(f"{NOTEBOOK.name}: {len(nb.cells)} cells, {len(errors)} errors, {len(ANALYSIS)} analysis paragraphs")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
