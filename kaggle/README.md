# Menandai YouTube dengan encoder di Kaggle

Tujuan: menandai sekitar 4 juta komentar dan live chat YouTube dengan model yang sudah dilatih, memakai GPU T4 x2 di Kaggle. Hasilnya diunduh lalu digabung ke korpus lokal.

## 1. Siapkan berkas (di laptop)

```
node scripts/py.mjs run analysis/.venv-gpu analysis/export_for_kaggle.py
```

Hasilnya di `data/kaggle/` (folder ini tidak masuk git):

| Folder | Isi | Ukuran kira-kira |
|---|---|---|
| `encoder-model/` | `weights.pt`, `config.json`, `tokenizer.json`, `tokenizer_config.json`, `base/config.json` | 0,45 GB |
| `youtube-text/` | `part-000.jsonl` dst., tiap baris `{"id", "text"}` | beberapa ratus MB sampai 1 GB |

Teks di `youtube-text` hanya berisi `id` dan teks. Tidak ada kunci penulis, akun, waktu, atau metadata lain. @mention sudah diganti `@user`.

## 2. Unggah sebagai dua dataset privat

Kaggle → Datasets → New Dataset. Buat dua dataset, keduanya **Private**:

1. Nama `encoder-model`: seret seluruh isi folder `data/kaggle/encoder-model/` (termasuk subfolder `base`).
2. Nama `youtube-text`: seret seluruh berkas `part-*.jsonl` dari `data/kaggle/youtube-text/`.

Akun Kaggle perlu diverifikasi nomor telepon supaya GPU bisa dipakai (Settings → Phone Verification).

## 3. Jalankan notebook

1. Notebook baru → File → Import Notebook → pilih `kaggle/tag_youtube.ipynb`.
2. Add Input → pilih kedua dataset di atas.
3. Session options → Accelerator: **GPU T4 x2**. Internet boleh mati (tidak dibutuhkan).
4. Jalankan sel 1 (menulis skrip), lalu sel 2 (uji cepat, 20.000 pesan). Lihat angka `msg/s` di akhir:
   - 4.000.000 dibagi (msg/s dikali 2 GPU) kira-kira jumlah detik yang dibutuhkan.
5. Kalau angkanya wajar, jalankan penuh: **Save Version → Save & Run All (Commit)**. Prosesnya jalan di server Kaggle, laptop boleh ditutup. Sel 3 menjalankan dua proses, satu per GPU.

Kalau sesi terputus, jalankan lagi: bagian (`part-*.jsonl`) yang sudah selesai dilewati. Sebuah bagian baru muncul di folder hasil kalau sudah lengkap.

## 4. Ambil hasil

Tab **Output** pada versi notebook yang selesai → unduh `labels-encoder-youtube.zip` (isi: `part-000.jsonl` dst.). Taruh di `data/corpus/`, lalu kabari saya untuk digabung.

Format hasil sama dengan `labels-encoder.jsonl` lokal:
`{"message_id", "labels", "label_source": "encoder", "scores", "other_scores"}`.

## Semua platform dengan model terbaru (encoder-v3)

Skor transformer untuk **semua** platform dihitung di Kaggle; label akhirnya disusun di laptop bersama skor TF-IDF.

1. Siapkan berkas (teks YouTube yang sudah diunggah tetap dipakai):
   ```
   node scripts/py.mjs run analysis/.venv-gpu analysis/export_for_kaggle.py --model encoder-v3 --model-only
   node scripts/py.mjs run analysis/.venv-gpu analysis/export_for_kaggle.py --platforms x,threads,tiktok --name other-text --text-only
   ```
2. Unggah sebagai dataset privat:
   - `data/kaggle/encoder-model-v3/` (termasuk subfolder `base`) → nama `encoder-model-v3`
   - `data/kaggle/other-text/` (3 berkas, 63 MB, X + Threads + TikTok) → nama `other-text`
   - `youtube-text` sudah ada dari sebelumnya.
3. Notebook: impor ulang `kaggle/tag_youtube.ipynb` (skripnya berubah). Pasang **satu** dataset model (`encoder-model-v3`, lepas yang lama) dan **kedua** dataset teks (`youtube-text` dan `other-text`). GPU T4 x2. Jalankan sel uji lalu Save & Run All.
4. Unduh `labels-encoder-youtube.zip` (nama lama, isinya semua bagian), ekstrak `*.jsonl` ke `data/corpus/scores-v3-youtube/`.
   Berkasnya bernama `youtube-text-part-NNN.jsonl` dan `other-text-part-NNN.jsonl`, isi `{"id", "s": [skor per label]}`.
5. Susun label akhir (skor TF-IDF dihitung di laptop dengan `train_encoder_v3.py score-tfidf`):
   ```
   node scripts/py.mjs run analysis/.venv-gpu analysis/train_encoder_v3.py compose
   ```
   Hasil: `data/corpus/labels-v3.jsonl` (`label_source: "model-v3"`).

## Catatan

- Label yang tertulis di `labels` hanya TOXIC, TEMPLAT, KEKERASAN, dan JUDOL_PROMO (yang lolos batas precision di data uji). Skor SARA, TUDUHAN, dan label lain ada di `other_scores`.
- Untuk JUDOL_PROMO, TF-IDF (silver) lebih akurat di data uji (F1 0,92 vs 0,84). Pakai silver untuk label itu.
- Label ini tebakan model yang dilatih dari label AI. Jangan digabung dengan label manusia.
- Setelah selesai, hapus dataset dan notebook di Kaggle kalau tidak dipakai lagi.
