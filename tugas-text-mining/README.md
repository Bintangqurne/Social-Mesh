# Deteksi Akun Buzzer dengan Text Mining

Notebook utama: **`buzzer_text_mining.ipynb`**. Notebook ini sudah dijalankan dari awal sampai akhir, dan semua output (tabel dan
grafik) tersimpan di dalam file. Isinya: dataset, pemeriksaan data, EDA, text preprocessing bahasa Indonesia, representasi teks,
text mining (chi-square, log-odds, topic modeling NMF, narasi kembar), word embedding (Word2Vec, FastText), contextual embedding
(IndoBERT, IndoBERTweet), perbandingan 5 embedding × 5 algoritma, fine-tuning IndoBERTweet, ensemble, evaluasi di data uji gold dengan bootstrap, interpretasi, dan
analisis kesalahan.

## Isi folder

| Berkas | Isi |
|---|---|
| `buzzer_text_mining.ipynb` | Notebook lengkap beserta output |
| `data/accounts.csv` | 1.115 akun: `split` (latih/uji_gold), label, label penilai A/B, 49 fitur perilaku dan jaringan |
| `data/messages.csv.gz` | 18.892 pesan milik akun-akun tersebut (maks. 300 per akun) |
| `data/embeddings/IndoBERT.npz`, `IndoBERTweet.npz` | Embedding akun (768 dimensi) hasil IndoBERT dan IndoBERTweet, disimpan agar notebook tidak perlu GPU |
| `data/finetune/IndoBERTweet_*.npz` | Skor hasil fine-tuning IndoBERTweet (5 fold validasi silang + 1 run akhir), disimpan karena pelatihan ±2,7 jam |
| `finetune_cell.py`, `run_finetune.py` | Kode fine-tuning (dipakai notebook bagian 7.8) dan skrip untuk menjalankannya terpisah dari notebook |
| `requirements.txt` | Library yang dibutuhkan |
| `prepare_dataset.py` | Cara `data/` dibuat dari korpus Social-Mesh (butuh repositori lengkap; **tidak perlu** dijalankan untuk notebook) |
| `build_notebook.py`, `analysis.md` | Sumber notebook: sel kode dan paragraf analisis. `build_notebook.py` menyusun lalu menjalankan notebook |

## Dataset

- **Sumber:** korpus Social-Mesh, hasil scraping komentar publik X, YouTube, dan Threads tentang isu politik dan judi online
  Indonesia, dikumpulkan tahun 2026.
- **Label:** per akun: `buzzer`, `normal`, `judol`, `ragu`, `buang`. Data latih dinilai oleh penilai utama; akun yang ia beri
  `ragu` diisi penilai lain bila ada (kolom `label_source`). Data uji gold (150 akun yang belum pernah dilihat) dinilai dua penilai
  terpisah (`label_A`, `label_B`), dan `label` diisi hanya bila keduanya sepakat.
- **Privasi:** `authorKey` adalah hash HMAC dengan salt rahasia; @mention diganti `@user`; tautan dipotong menjadi domain; ID pesan
  dan thread asli dibuang. Teks tetap berasal dari orang sungguhan, jadi **jangan unggah dataset ini ke tempat publik**. Jika
  pengumpulan tugas memerlukan tautan, bagikan secara terbatas (misalnya Google Drive dengan akses khusus penilai).

## Menjalankan

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook buzzer_text_mining.ipynb      # lalu Run All
```

Notebook hanya membaca folder `data/` dan selesai dalam sekitar 5 menit. Daftar stopword NLTK diunduh otomatis bila belum ada.
`torch` dan `transformers` hanya dibutuhkan jika `data/embeddings/` atau `data/finetune/` dihapus. Notebook lalu menghitung ulang embedding IndoBERT dan
IndoBERTweet: sekitar 8 menit per model di GPU GTX 1650, lebih lama di CPU, dan model diunduh dari Hugging Face sekitar 500 MB per
model.
Jika `data/finetune/` dihapus, fine-tuning berjalan ulang di notebook (±26 menit per run, 6 run di GTX 1650). Lebih aman dijalankan
terpisah dengan `python run_finetune.py`, yang melanjutkan dari run yang sudah tersimpan bila terhenti.
Untuk menyusun dan menjalankan ulang notebook dari sumbernya: `python build_notebook.py`.

## Hasil utama (PR-AUC; pembanding acak: CV 0,430, uji 0,292)

| Model | Validasi silang | Uji gold | Selang 95% uji (bootstrap) |
|---|---|---|---|
| M4 fitur perilaku & jaringan + Logistic (**terpilih oleh CV**) | **0,922** | 0,833 | 0,697–0,932 |
| M2 TF-IDF + Logistic | 0,912 | 0,866 | 0,741–0,953 |
| M3 TF-IDF + fitur teks + Logistic | 0,896 | 0,902 | 0,799–0,976 |
| Word2Vec + Random Forest | 0,914 | 0,892 | 0,787–0,967 |
| IndoBERTweet + Random Forest | 0,913 | 0,946 | 0,874–0,991 |
| IndoBERT + MLP | 0,901 | 0,967 | 0,913–0,997 |
| M6 IndoBERTweet + fitur teks + perilaku + Logistic | 0,916 | 0,961 | 0,906–0,996 |
| IndoBERTweet fine-tuned (4 lapisan teratas) | 0,912 | 0,968 | 0,911–1,000 |
| Ensemble M3 + M6 + IndoBERTweet fine-tuned | **0,927** | **0,971** | 0,916–1,000 |

Rata-rata PR-AUC uji per embedding (5 algoritma): IndoBERTweet 0,927, IndoBERT 0,926, FastText 0,898, Word2Vec 0,880, TF-IDF 0,844.
Kesepakatan penilai di data uji gold: Cohen's kappa 0,595.
Model terpilih M4 ditentukan oleh aturan yang ditetapkan sebelum fine-tuning dan ensemble ditambahkan (CV tertinggi di antara M1–M5).
Empat model teratas di uji (IndoBERT + MLP, M6, fine-tuned, ensemble) tidak berbeda nyata satu sama lain menurut bootstrap.
