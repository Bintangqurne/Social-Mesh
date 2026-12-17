# Judol Dataset Builder

CLI TypeScript untuk mengumpulkan dan menyiapkan dataset teks berbahasa Indonesia bagi riset deteksi promosi judi online. V1 hanya menangani discovery, collection, import file lokal, normalisasi, deduplikasi, candidate prioritization, statistik, dan export. Project ini tidak berisi model ML/LLM, dashboard, moderasi otomatis, atau production deployment.

`candidate` bukan ground truth `JUDOL_PROMOTION`. Skor hanya membantu menentukan urutan manual annotation. Teks diskusi, kritik, berita, dan hard negatives tetap dipertahankan.

## Persyaratan dan setup

- Node.js 20.6 atau lebih baru
- npm
- Untuk collector Python di `references/`: [uv](https://docs.astral.sh/uv/) (disarankan, ikut memasang Python 3.12) atau Python 3.10+, serta Google Chrome

```bash
npm install
cp .env.example .env
```

Script `*:setup` dan collector Python dijalankan lewat `scripts/py.mjs`, sehingga perintah yang sama berlaku di Windows, Linux, dan macOS. Lokasi Chrome dicari otomatis; set `CHROME_PATH` bila terpasang di tempat lain.

### Menjalankan atau melanjutkan semua collector

```bash
npm run collect:all            # YouTube (API dan tanpa API), X, Threads, TikTok
npm run collect:all -- x threads   # hanya collector tertentu
npm run collection:status      # jumlah record per platform
```

Setiap collector menyimpan checkpoint sendiri. Menghentikan perintah ini (Ctrl+C, menutup terminal, atau mematikan komputer) tidak menghapus data; menjalankannya lagi melanjutkan dari video, post, dan topik yang belum selesai. Log ada di `logs/collect/`. Topik pencarian X dan Threads dibaca dari `data/input/x-queries.txt`, dan akun TikTok yang dipantau dari `data/input/tiktok-candidates.txt`.

### Korpus gabungan untuk analisis

```bash
npm run corpus:setup    # sekali: membuat analysis/.venv (hanya pustaka standar Python)
npm run corpus:build    # membaca data/raw/*, menulis data/corpus/
npm run corpus:test
```

`corpus:build` hanya membaca, jadi aman dijalankan selagi collector berjalan (sekitar 3 menit untuk 500 ribu record). Hasilnya di `data/corpus/`:

- `messages.jsonl`: satu skema untuk semua platform (`thread_id`, `parent_id`, `author_key`, umur akun saat posting, `cluster_id`, `cluster_size`, `cluster_authors`, `flags`, `split`).
- `accounts.jsonl`: snapshot akun ditambah fitur perilaku (`max_burst_5min`, `median_gap_seconds`, `gap_variation`, `duplicate_ratio`, `url_ratio`, `hour_entropy`, dan lainnya).
- `clusters.jsonl`: teks yang berulang, dengan jumlah akun, jumlah thread, rentang menit, dan porsi akun baru.
- `annotation-sample.csv`: sampel berstrata untuk pelabelan manual, lengkap dengan teks induk. Kolom `segments` dan `label_notes` diisi manual.
- `corpus-report.json`: jumlah dan kualitas data.

### Penemu pola

```bash
npm run corpus:patterns   # membaca data/corpus/, menulis patterns.json dan suspects.jsonl
```

`patterns.json` memuat istilah yang khas pada teks terkoordinasi, nama brand yang dipecah dengan spasi untuk menghindari filter ("Garu da Ho ki" menjadi `garudahoki`), token mirip brand, domain yang dibagi banyak akun, kelompok akun yang berulang kali memposting teks sama, dan hari dengan lonjakan pembuatan akun (dihitung per platform, diurutkan menurut rasio teks duplikat; lonjakan saja bukan bukti, karena YouTube membuat channel baru saat orang pertama kali berkomentar). `suspects.jsonl` mendaftar akun yang punya bukti dari **minimal dua keluarga berbeda** (teks, akun, jaringan, waktu). Semuanya **kandidat untuk dicek manual, bukan label**: komentar yang menyalin slogan populer juga banyak yang sah.

Teks yang berulang **dikelompokkan, tidak dibuang**: teks yang sama dari banyak akun adalah sinyal untuk buzzer dan spam judol. Kunci kelompok mengabaikan URL, mention, angka, tanda baca, emoji, dan huruf gaya unicode, jadi varian satu templat masuk kelompok yang sama. Teks pendek (di bawah 3 kata dan 15 karakter) tidak dikelompokkan.

Pembagian `train`/`validation`/`test` (80/10/10) dilakukan **per thread**, sehingga balasan dan post induknya tidak terpisah antar split. Akun yang sama tetap bisa muncul di beberapa split. Catatan penting:

- Timestamp YouTube tanpa API hanya perkiraan dari waktu relatif ("2 hari lalu"), jadi ditandai `time_precision: coarse` dan tidak ikut perhitungan burst.
- `authorKey` berbeda per platform dengan sengaja, jadi akun tidak ditautkan lintas platform. Hanya YouTube komentar dan YouTube live chat yang berbagi kunci.
- `max_burst_5min` pada live chat TikTok dan YouTube wajar tinggi (penonton aktif); bandingkan dengan akun lain di platform yang sama, bukan lintas platform.

Parameter untuk segmen selain judol (buzzer, black campaign, SARA, dan lainnya) dijelaskan di [docs/negative-segments.md](docs/negative-segments.md).

### Pelabelan

```bash
npm run corpus:label -- show --count 200    # baris sampel yang belum berlabel
npm run corpus:label -- apply < batch.tsv   # tab: indeks, label, keyakinan[, catatan]
npm run corpus:silver                       # melatih TF-IDF + regresi logistik, menandai seluruh korpus
```

Ada dua jenis label, dan keduanya **bukan label manusia**:

- `labels-ai.jsonl`: dibuat model bahasa untuk baris `annotation-sample.csv` (`label_source: "ai"`). Skemanya multi-label (JUDOL_PROMO, JUDOL_DISKUSI, JUDOL_PARTISIPASI, SARA, TOXIC, KEKERASAN, SCAM, PORNO_SPAM, TUDUHAN, TEMPLAT, IKLAN, NONE, UNCERTAIN). Panduannya di `analysis/labeling-guide.md`.
- `labels-silver.jsonl`: tebakan pengklasifikasi klasik (tanpa transformer) yang belajar dari label AI, untuk **seluruh** pesan (`label_source: "silver"`). Hanya label yang lolos validasi silang 5 lipat (presisi ≥ 0,65 dan recall ≥ 0,3) yang ditulis; sisanya ada di `silver-report.json` beserta angkanya. Label yang tidak lolos tidak muncul, jadi pesan tanpa label silver bukan berarti bersih.

Gunakan keduanya untuk eksplorasi dan weak supervision. Untuk evaluasi yang bisa dipercaya, verifikasi sampel dengan `npm run corpus:label -- check` dan pakai label manusia sebagai standar.

### Web pelabelan

Aplikasi Next.js di `web/` (dari template shadcn-admin, desain tidak diubah) untuk melabeli pesan secara manual.

```bash
npm run corpus:sqlite   # sekali, dan setiap korpus dibangun ulang: data/corpus/corpus.sqlite (sekitar 1,4 GB, 4 menit)
npm run web:install     # sekali; butuh Node 22 atau lebih baru, pnpm dipasang lewat corepack
npm run web:dev         # http://127.0.0.1:3000 (hanya terbuka dari komputer ini)
```

- **Dashboard**: jumlah per label (AI, silver, manusia) dan, setelah kamu melabeli, presisi dan recall label otomatis terhadap label manusia.
- **Antrean**: seluruh 2,6 juta pesan dengan filter platform, jenis, label silver, label AI, status, ukuran klaster, dan pencarian teks. Filternya ada di URL.
- **Labeli**: satu pesan per layar dengan teks induk, konteks thread, dan saran mesin. Pintasan: `1`–`0` label, `I` iklan, `N` komen biasa, `U` tidak yakin, `H`/`M`/`L` keyakinan, `A` pakai saran, `Enter` simpan dan lanjut, `S` lewati, `B` kembali, `Esc` keluar dari kolom catatan.
- **Ekspor**: label manusia sebagai JSONL (bentuk sama dengan `labels-ai.jsonl`, `label_source: "human"`) atau CSV.

Label manusia disimpan di `data/labels/human.sqlite`, **di luar** `data/corpus/`, supaya tidak hilang saat korpus dibangun ulang. File itu tidak ikut Git, jadi cadangkan sendiri. Folder `web/` juga tidak ikut Git karena template-nya berlisensi berbayar. Halaman demo bawaan template masih ada dan bisa dibuka lewat URL (misalnya `/original/tasks`), tetapi tidak ditampilkan di sidebar; menambahkannya lagi cukup lewat `web/src/data/sidebar-data.tsx`.

### Buzzer

Buzzer dinilai per akun, bukan per pesan (lihat [docs/negative-segments.md](docs/negative-segments.md)). Urutannya:

```bash
npm run corpus:buzzer-features   # sekitar 5 menit: fitur akun dan jaringan -> data/export/buzzer-eda/account-extra.csv
npm run web:dev                  # halaman /buzzer: dua penilai menilai annotation-sample.csv (judol / buzzer / normal / buang / ragu)
npm run corpus:buzzer-merge      # gabungkan berkas ekspor tiap penilai (data/labels/buzzer-labels-*.csv), hitung Cohen's kappa
npm run corpus:buzzer-train      # model akun pertama: validasi silang, skor akun X, kandidat ronde berikutnya
npm run corpus:buzzer-round2     # sampel ronde 2 dari kandidat itu (sekali; menolak menimpa tanpa --force)
npm run corpus:buzzer-texts       # sampai 10 pesan per akun sampel untuk web (annotation-texts.csv); jalankan lagi setelah ronde baru
npm run corpus:buzzer-communities  # community-review.md: komunitas terbesar dan terseragam, dengan teks dan post yang diserbu
```

- `corpus:buzzer-features` menambah fitur yang tidak ada di `accounts.jsonl`. Pertama, fitur akun: follower, following, post per hari, avatar bawaan, bio, dan bentuk handle. Kedua, fitur perilaku: porsi pesan di satu post, jeda membalas pesan induk, dan aktif mendadak setelah lama diam. Ketiga, fitur jaringan. Dua akun dianggap terhubung bila membalas post yang sama dalam 5 menit di minimal 3 post berbeda, atau memposting teks yang sama dalam 1 jam untuk minimal 2 teks berbeda, atau memakai tagar yang sama dalam 1 jam pada minimal 3 hari berbeda, atau membagikan link yang sama dalam 1 jam untuk minimal 2 link berbeda (t.co dan link platform tidak dihitung). Akun yang terhubung dikelompokkan menjadi komunitas, lalu diukur seberapa seragam komunitas itu (porsi akun yang dibuat di minggu yang sama, avatar bawaan, median follower). Live chat dan waktu kasar YouTube tidak dipakai untuk fitur waktu. Hasilnya: `account-extra.csv`, `annotation-extra.csv` (hanya akun sampel, dibaca web), dan `communities.csv`. Butuh numpy, yang sudah terpasang di `analysis/.venv` bila `corpus:silver` berjalan.
- Web menampilkan fitur tambahan itu di kartu **Akun dan jaringan**, kecuali pada 100 akun bersama. Akun bersama tetap tampil seperti saat penilai pertama menilainya, supaya kappa bisa dibandingkan. Penilaian Buzzer bisa diberi jenis bukti (teks, waktu, akun, jaringan, target) dengan tombol `Q` sampai `T`. Bukti ikut diekspor dan digabung.
- Ronde 2 (`annotation-sample-round2.csv`) berisi akun skor tinggi, akun skor ragu, dan satu akun per komunitas jaringan, tanpa akun ronde 1 dan tanpa akun yang sudah dinilai. Pilih ronde di halaman `/buzzer`. Bagian A dan B tetap sama, dan tiap segmen punya 10 akun bersama. Di ronde 2, kartu Akun dan jaringan tampil di semua akun, termasuk akun bersama.
- `corpus:buzzer-communities` menulis `community-review.md` dan `community-review.csv` (dengan kolom `kesimpulan` untuk diisi). Isinya per komunitas: angka keseragaman, waktu aktif, post yang didatangi bersama (dengan tautan), teks yang diulang, contoh pesan, dan dugaan kasar. Berkas ini memuat komentar orang lain, jadi jangan dipublikasikan.
- `corpus:buzzer-train` membaca label gabungan, atau langsung `data/labels/buzzer.sqlite` bila belum digabung. Script ini membandingkan aturan sederhana, regresi logistik, dan gradient boosting, masing-masing dengan fitur lama saja dan dengan fitur baru. Fold dikelompokkan per komunitas, metriknya PR-AUC. Hasilnya: `buzzer-model-report.md`, `buzzer-scores.csv` (hanya platform dengan >= 20 akun berlabel), dan `next-round-candidates.csv` (skor tinggi, skor ragu, dan anggota komunitas yang belum dinilai). Butuh pandas, jadi dijalankan dengan `analysis/.venv-gpu`.

Isi `.env` sesuai kebutuhan:

```env
YOUTUBE_API_KEY=
MAX_COMMENTS_PER_VIDEO=1000
MAX_VIDEOS_PER_RUN=100
COMMENT_REQUEST_DELAY_MS=100
REQUEST_RETRY_COUNT=3
MAX_MESSAGES_PER_LIVE=5000
LIVE_COLLECTION_DURATION_SECONDS=300
LIVE_COLLECTION_CONCURRENCY=3
LIVE_CHAT_MAX_RESULTS=2000
PRESCAN_MESSAGES_PER_LIVE=300
PRESCAN_MAX_DURATION_SECONDS=30
PRESCAN_PROMOTION_SCORE=70
PRESCAN_UNCERTAIN_SCORE=40
PRESCAN_MIN_STREAM_SCORE=50
PRESCAN_CACHE_TTL_MINUTES=60
PRESCAN_MEDIUM_SCORE=20
PRESCAN_HIGH_SCORE=50
PRESCAN_VERY_HIGH_SCORE=75
CONTINUOUS_DISCOVERY_INTERVAL_MINUTES=15
CONTINUOUS_CYCLE_INTERVAL_MINUTES=15
CONTINUOUS_TOP_CANDIDATES=20
CONTINUOUS_COLLECT_MEDIUM_RISK=false
CONTINUOUS_MAX_API_REQUESTS_PER_CYCLE=500
CONTINUOUS_MAX_API_REQUESTS_PER_RUN=5000
SYNTHETIC_SEED=1337
SYNTHETIC_DATASET_SIZE=20000
SYNTHETIC_PROMOTION_RATIO=0.45
SYNTHETIC_DISCUSSION_RATIO=0.15
SYNTHETIC_NON_JUDOL_RATIO=0.30
SYNTHETIC_UNCERTAIN_RATIO=0.10
SYNTHETIC_OBFUSCATION_RATE=0.25
SYNTHETIC_TYPO_RATE=0.10
SYNTHETIC_EMOJI_RATE=0.25
SYNTHETIC_MIN_TEXT_LENGTH=8
HARD_NEGATIVE_SIZE=5000
MAX_SYNTHETIC_RATIO=0.40
CANDIDATE_THRESHOLD=40
NEGATIVE_SAMPLE_SIZE=10000
RANDOM_SEED=2026
OUTPUT_DIR=./data
```

Semua nilai divalidasi saat command berjalan. `YOUTUBE_API_KEY` hanya wajib untuk command YouTube; pipeline file lokal tetap dapat dijalankan tanpa key.

## Menyiapkan YouTube Data API v3

1. Buat atau pilih project di [Google Cloud Console](https://console.cloud.google.com/).
2. Buka **APIs & Services → Library**, lalu enable **YouTube Data API v3**.
3. Buka **APIs & Services → Credentials**, buat API key, dan batasi key ke YouTube Data API v3 bila memungkinkan.
4. Masukkan key ke `YOUTUBE_API_KEY` dalam `.env`.

Collector dan discovery hanya memakai endpoint resmi `videos.list`, `search.list`, `channels.list`, dan `commentThreads.list`. Tidak ada browser scraping, endpoint internal, atau bypass rate limit.

## Alur YouTube

```bash
npm run dataset -- discover:videos
npm run dataset -- discover:live
```

Hasil video discovery disimpan ke `data/raw/youtube/discovered-videos.json`. Discovery tidak mengambil komentar.

### Livestream Discovery

```bash
npm run dataset -- discover:live
```

Command menjalankan tujuh query Indonesia dari `src/youtube/live.config.ts`, menggabungkan stream yang ditemukan beberapa query, lalu mengambil metadata video dan negara channel dalam batch maksimal 50 ID. Hasil diurutkan terutama berdasarkan `concurrentViewers`.

Output:

- `data/raw/youtube/discovered-live.json` — semua livestream unik beserta `youtubeUrl` yang dihitung langsung dari `videoId`, `discoveredFrom`, metadata live, status chat, country, dan timestamp `discoveredAt`.
- `data/raw/youtube/discovered-live.csv` — versi tabular untuk inspeksi.
- `data/raw/youtube/live-with-chat.json` — hanya stream dengan `activeLiveChatId`.
- `data/input/live-video-ids.txt` — satu video ID ber-live-chat per baris, siap menjadi input collector live chat berikutnya.

Hasil yang berumur maksimal 15 menit digunakan kembali untuk menghemat quota. Gunakan force jika memang perlu discovery baru:

```bash
npm run dataset -- discover:live -- --force
```

`regionCode=ID` dan `relevanceLanguage=id` hanyalah signal discovery, bukan bukti lokasi channel. Field `isIndonesianChannel` bernilai `true` hanya ketika YouTube menyediakan `snippet.country === "ID"`; metadata country yang kosong disimpan sebagai `null` dan stream tidak dibuang.

### Judol Live Pre-Scan

Pre-scan mengambil sample kecil dari `live-with-chat.json`, lalu memberi ranking berdasarkan kepadatan indikasi promosi judol yang explainable. Ia tidak menjalankan discovery, ML, LLM, atau moderasi.

```bash
npm run dataset -- prescan:live
npm run dataset -- prescan:live -- --limit 20
npm run dataset -- prescan:live -- --video VIDEO_ID --verbose
npm run dataset -- prescan:live -- --top 20
npm run dataset -- prescan:live -- --force
```

`--limit` membatasi jumlah stream yang dipindai. `--top` tidak membatasi scan; flag ini hanya membatasi kandidat tertinggi yang ditulis. Per-message detector membedakan `JUDOL_PROMOTION`, `JUDOL_DISCUSSION`, `UNCERTAIN`, dan `NON_JUDOL`, dengan signal gambling/transaksi/promosi/URL/brand serta penalty diskusi anti-judi, konteks hardware, dan burung/kicau.

Output:

- `data/prescan/live/<VIDEO_ID>.json` — metrik stream dan signal frequency.
- `data/prescan/progress.json` — cache/resume progress.
- `data/reports/live-judol-ranking.json` dan `.csv` — ranking semua hasil yang dipindai.
- `data/input/top-live-candidates.txt` dan `.json` — stream dengan score minimal `PRESCAN_MIN_STREAM_SCORE`.

`judolScore` dan severity mengukur **kepadatan indikasi promosi pada sample chat**, bukan menyatakan channel sebagai channel judi. Report fresh digunakan kembali selama `PRESCAN_CACHE_TTL_MINUTES`; `--force` mengabaikan cache.

### Live-chat Collection

Collector membaca `data/raw/youtube/live-with-chat.json`; command ini tidak menjalankan discovery ulang. `authorDetails` diminta hanya untuk membuat `authorKey` pseudonim dan peran chat (verified, owner, moderator, member).

Snapshot adalah mode default dan mengambil satu halaman recent chat dari setiap stream:

```bash
npm run dataset -- collect:live
npm run dataset -- collect:live -- --mode snapshot --limit 20
```

Monitor mengikuti `nextPageToken`, selalu menunggu sekurangnya `pollingIntervalMillis` dari YouTube, dan berhenti saat mencapai `MAX_MESSAGES_PER_LIVE`, `LIVE_COLLECTION_DURATION_SECONDS`, atau ketika live chat berakhir:

```bash
npm run dataset -- collect:live -- --mode monitor --limit 3
```

Untuk debugging satu stream atau mengambil ulang stream yang sudah selesai:

```bash
npm run dataset -- collect:live -- --video VIDEO_ID
npm run dataset -- collect:live -- --video VIDEO_ID --force
```

Untuk monitor hanya kandidat bernilai tinggi dari pre-scan:

```bash
npm run dataset -- collect:live -- \
  --input data/input/top-live-candidates.txt \
  --mode monitor
```

Output per stream berada di `data/raw/youtube/live-chat/<VIDEO_ID>/`:

```text
metadata.json
messages.json
messages.csv
checkpoint.json
```

Checkpoint ditulis setelah setiap halaman. Status `COMPLETED` dan `ENDED` dilewati pada rerun kecuali memakai `--force`; stream `IN_PROGRESS` atau `FAILED` melanjutkan `nextPageToken` bila tersedia. `SIGINT`/`SIGTERM` menghentikan polling baru, menyimpan state terakhir, lalu mencetak ringkasan.

Gabungkan seluruh hasil collection dengan:

```bash
npm run dataset -- combine:live
```

Output global:

- `data/raw/youtube/all-live-chat.csv` dan `.json` — semua tipe event, deduplikasi berdasarkan `messageId`.
- `data/raw/youtube/live-chat-text.csv` — hanya `textMessageEvent` non-kosong.
- `data/reports/live-chat-collection.json` — statistik collection dan stream teratas.

Collector menyimpan ID message, ID video/live-chat, teks, tipe event, timestamp, `authorKey`, dan peran chat penulis. Nama author, ID channel author, URL, serta profile image tidak disimpan.

### Continuous autonomous runner

Untuk menjalankan discovery → pre-scan → ranking → collection kandidat → combine secara berulang tanpa memasukkan link YouTube manual:

```bash
npm run dataset -- run:continuous
npm run dataset -- run:continuous -- --hours 8
npm run dataset -- run:continuous -- --cycles 10
npm run dataset -- run:continuous -- --verbose
```

Setiap cycle melakukan discovery baru ketika `CONTINUOUS_DISCOVERY_INTERVAL_MINUTES` telah lewat; cycle lain memakai cache discovery agar tidak memboroskan API. Hanya stream aktif yang score-nya minimal `PRESCAN_MIN_STREAM_SCORE` dikumpulkan. Set `CONTINUOUS_COLLECT_MEDIUM_RISK=true` untuk turut mempertimbangkan score medium. Prioritasnya deterministik: score tertinggi, koleksi terdangkal, stream terbaru, lalu aktivitas sample/viewer; kandidat dibatasi `CONTINUOUS_TOP_CANDIDATES` dan tidak pernah dibuat-buat bila tidak ada yang lolos threshold.

Collector continuous memakai mode monitor, checkpoint dan `nextPageToken` existing, serta deduplikasi utama dengan `messageId`. Stream yang sudah berakhir ditandai `ENDED` dan tidak dipilih lagi; stream yang masih aktif dapat melanjutkan pengambilan message baru tanpa mengulang history. `SIGINT`/`SIGTERM` menghentikan schedule/poll berikutnya, menyimpan seluruh state, lalu keluar bersih.

Output tambahan:

- `data/state/continuous-runner.json`, `continuous-seen-videos.json`, dan `health.json` — state resumable, registry stream, serta status API/error terakhir.
- `data/reports/continuous/cycle-0001.json` dan seterusnya — hasil per cycle, kandidat serta `youtubeUrl`.
- `data/reports/continuous-summary.json` — agregat proses/dataset saat ini.
- `data/reports/youtube-live-links.csv` dan `high-judol-live-links.csv` — link siap dibuka manual, ranking, score, dan status.
- `logs/continuous.log` — detail phase yang tetap dicatat saat terminal berjalan ringkas.

`CONTINUOUS_MAX_API_REQUESTS_PER_CYCLE` dan `CONTINUOUS_MAX_API_REQUESTS_PER_RUN` adalah guard lokal berbasis jumlah request, bukan perhitungan resmi Google quota units. Bila guard cycle tercapai, checkpoint disimpan dan runner menunggu cycle berikutnya; bila API YouTube mengembalikan quota exceeded, runner menyimpan state lalu berhenti agar tidak berulang kali retry.

### Synthetic dataset generator

Generator sintetis memakai template dan PRNG seeded; ia tidak memakai API LLM, tidak mengambil YouTube, dan tidak menghasilkan URL judi aktif, kontak pribadi, atau identitas pengguna. Setiap record eksplisit bertanda `source: "synthetic"` dan `synthetic: true`, sehingga tidak dapat tertukar dengan data nyata.

```bash
npm run dataset -- generate:synthetic
npm run dataset -- generate:synthetic -- --size 1000 --seed 42
npm run dataset -- generate:synthetic -- --label JUDOL_PROMOTION --difficulty hard
npm run dataset -- generate:hard-negatives -- --size 500 --seed 42
```

Outputnya adalah:

- `data/synthetic/synthetic-judol.csv` dan `.json` — empat label: `JUDOL_PROMOTION`, `JUDOL_DISCUSSION`, `NON_JUDOL`, dan `UNCERTAIN`.
- `data/synthetic/generation-report.json` — seed, distribusi label/difficulty/variasi, duplicate rejection, serta statistik template dan panjang teks.
- `data/synthetic/hard-negatives.csv` — contoh hardware, burung/kicau, gaming, olahraga, percakapan umum, serta diskusi anti-judol yang tetap berlabel `JUDOL_DISCUSSION`.

`SYNTHETIC_*_RATIO` harus berjumlah tepat `1`. Seed dan konfigurasi yang sama menghasilkan dataset yang sama. Generator menolak `normalizedText` duplikat dan memakai domain reserved `example.invalid` untuk pola destination. Brand seperti `nova88` atau `spin77` bersifat fiktif dan diberi metadata `fictionalBrand: true`.

Synthetic tidak ikut merge secara default. Untuk memasukkannya secara eksplisit:

```bash
npm run dataset -- merge -- --include-synthetic
```

Jika porsi synthetic melampaui `MAX_SYNTHETIC_RATIO`, command hanya memberi peringatan. Gunakan data sintetis untuk augmentasi training; validation dan test set di tahap ML mendatang harus terutama berasal dari data nyata yang diberi label manual, bukan data hasil generator.

Tambahkan satu video ID per baris ke `data/input/videos.txt`, lalu jalankan:

```bash
npm run dataset -- collect:videos
```

Setiap video menghasilkan `metadata.json`, `comments.json`, dan `comments.csv` di `data/raw/youtube/videos/<VIDEO_ID>/`. Progress ditulis setelah setiap video ke `data/raw/youtube/progress.json`; rerun melewati video yang selesai. Untuk sengaja mengambil ulang:

```bash
npm run dataset -- collect:videos --force
```

Tambahkan `--authors` untuk ikut menyimpan snapshot channel tiap penulis komentar (tanggal buat channel, subscriber, jumlah video) ke `accounts.json` dan `accountAgeDaysAtPost` ke tiap komentar. Ini memakai satu request `channels.list` per 50 penulis, dan hanya bisa dilakukan saat koleksi karena ID channel tidak disimpan:

```bash
npm run dataset -- collect:videos -- --authors
```

Satu video yang gagal tidak menghentikan batch. Error sementara (`429`, `500`, `502`, `503`, `504`, dan network timeout tertentu) memakai exponential backoff. Quota habis atau API key tidak valid menghentikan batch dengan checkpoint tersimpan.

Untuk daftar video besar dari channel berita, gunakan daftar yang sudah dihasilkan tanpa mengubah `videos.txt`:

```bash
npm run dataset -- collect:videos -- --input data/input/news-channel-video-ids.txt --all
```

`--all` memproses seluruh ID yang belum selesai, mengambil komentar tingkat atas beserta balasannya, dan meniadakan batas `MAX_COMMENTS_PER_VIDEO` untuk command tersebut. Koleksi berhenti aman saat quota habis; rerun command yang sama melanjutkan ID yang belum selesai dari file progress khusus input tersebut.

Chat live/replay tidak tersedia untuk setiap video. Untuk mencoba semua kandidat yang memiliki `activeLiveChatId` pada saat daftar tautan dibuat, jalankan:

```bash
npm run dataset -- collect:live -- --input data/input/news-channel-video-links.json --mode snapshot
```

Pesan chat disimpan per video di `data/raw/youtube/live-chat/<VIDEO_ID>/`. Video tanpa chat aktif/replay tidak dipaksa atau di-scrape; YouTube akan menandainya berakhir bila chat replay sudah tidak tersedia.

Jika quota API resmi habis, dua repository referensi dapat dipakai untuk melanjutkan komentar biasa dan mencoba chat/replay tanpa API key milik project:

```bash
npm run youtube:no-api:setup
npm run youtube:no-api:collect
```

Runner hanya memilih video yang belum selesai pada checkpoint news-channel, menyimpan checkpoint setelah setiap tahap, dan menulis hasil ke format raw yang sama. Field identitas penulis dari library upstream (nama, channel ID, dan foto) tidak disimpan; channel ID hanya dipakai untuk membuat `authorKey`. Livestream aktif dibatasi 120 detik per eksekusi; replay chat yang tersedia dibaca sampai selesai.

## Threads post/reply collector

Collector Python di `references/threads-collector/` memakai sesi browser lokal untuk membaca post publik dan respons pagination reply dari web Threads. Ia tidak melakukan post, like, follow, atau DM. Nama akun, handle, foto, dan bio tidak disimpan; penulis dicatat sebagai `authorKey` pseudonim beserta fitur akun di `accounts.json`.

```bash
npm run threads:setup
npm run threads:login
```

Setup memverifikasi instalasi Google Chrome sistem. Login dan 2FA/CAPTCHA dilakukan manual di jendela browser. Sesi hanya tersimpan lokal di `data/private/threads-browser-profile/` dan di-ignore Git. Setelah itu, tambahkan satu URL post per baris ke `data/input/threads-posts.txt`, lalu jalankan:

```bash
npm run threads:collect
# atau satu post:
npm run threads:collect -- --url https://www.threads.net/@akun/post/KODE
```

Hasil per post berada di `data/raw/threads/<POST_CODE>/records.json` dan `.csv`; checkpoint berada di `data/raw/threads/progress.json`. Collector berhenti setelah reply tidak lagi bertambah atau mencapai 120 aksi ekspansi/scroll per post.

Counter estimasi request dicetak setelah command YouTube. Command berikut menampilkan counter process saat ini (nol pada process baru):

```bash
npm run dataset -- quota
```

## Import dataset publik

Download dataset sendiri dan taruh file CSV/JSON di `data/input/imported/`. Project tidak mengunduh Kaggle atau Hugging Face secara otomatis. Daftarkan mapping di `data/input/dataset.config.json`:

```json
{
  "datasets": [
    {
      "name": "judol-kaggle",
      "file": "judol-kaggle.csv",
      "textColumn": "message",
      "labelColumn": "label",
      "source": "kaggle"
    },
    {
      "name": "toxic-indonesia",
      "file": "indonesian-toxic.json",
      "textColumn": "text",
      "labelColumn": "label",
      "source": "huggingface"
    }
  ]
}
```

`source` opsional (`youtube`, `tiktok`, `kaggle`, `huggingface`, `manual`, atau `unknown`). Jika tidak ada, source dikenali dari nama/file lalu fallback ke `manual`. JSON dapat berupa array record atau object dengan array `data`, `records`, atau `items`. Original label dipertahankan di `label` dan `metadata.originalLabel`.

```bash
npm run dataset -- import
```

## Uji connector TikTok LIVE (read-only)

Clone lokal di `references/TikTokLive/` dan `references/TikTok-Live-Connector/` dipakai hanya untuk evaluasi; keduanya di-ignore oleh Git project ini. Setup dependency reference terlebih dahulu:

```bash
npm run tiktok:setup
```

Untuk menguji chat dari akun yang sedang LIVE, gunakan salah satu command berikut. Username maupun URL LIVE diterima. Test berhenti otomatis setelah durasi yang dipilih dan tidak memakai cookie ataupun mengirim pesan ke TikTok.

```bash
npm run tiktok:test:connector -- --username namaakun --seconds 60
npm run tiktok:test:python -- --username https://www.tiktok.com/@namaakun/live --seconds 60
npm run tiktok:test:python -- --username namaakun --until-end
```

Gunakan `--until-end` untuk mengumpulkan hingga livestream berakhir. Test Python menulis setiap chat baru seketika ke `data/raw/tiktok/<roomId>-<timestamp>.csv` dan `.jsonl`. JSON Lines dipakai agar satu record JSON dapat di-append dan di-flush saat chat diterima, sehingga chat yang sudah tertangkap tidak hilang bila proses dihentikan. Kedua file memuat teks, ID pesan, room ID, waktu, URL LIVE, provenance `source: tiktok`, serta `authorKey` dan fitur akun pengirim (follower, following, verified, peran). Username, nama tampilan, dan bio pengirim tidak disimpan.

Kedua library bersifat tidak resmi dan berlisensi AGPL. Test ini belum menambahkan dependency mereka ke aplikasi utama ataupun memasukkan TikTok ke pipeline dataset. Lanjutkan integrasi hanya setelah memilih connector dan meninjau kewajiban lisensinya.

## Link video channel berita

Untuk menghasilkan URL video langsung dari CNN Indonesia, Kompas TV, Metro TV, tvOne, Liputan6, detikcom, dan Kompas.com, jalankan:

```bash
npm run youtube:news-links
```

Command mengambil maksimal 1.000 video terbaru per channel dan menyimpan `data/input/news-channel-video-links.json` serta `data/input/news-channel-video-ids.txt`. Gunakan `--limit` untuk nilai 1–5.000. File ID tersebut dapat dipakai nantinya oleh collector komentar biasa; `chat-downloader` hanya relevan untuk chat live atau chat replay, bukan kolom komentar video biasa.

## Commands pemrosesan

```bash
npm run dataset -- combine:youtube
npm run dataset -- normalize
npm run dataset -- dedupe
npm run dataset -- candidates
npm run dataset -- merge
npm run dataset -- sample:negative
npm run dataset -- stats
npm run dataset -- export
```

- `combine:youtube` menggabungkan output per-video dan menghapus duplikat ID komentar.
- `normalize` membuat Unicode/case/whitespace konsisten tanpa menghapus URL, emoji, angka, atau simbol. Raw `text` tidak berubah.
- `dedupe` menghapus exact ID dan exact `normalizedText` menggunakan `Set`/`Map`; record berlabel diprioritaskan saat teks sama.
- `candidates` menerapkan signal gambling, obfuscation konservatif, transaksi, promosi, klaim uang, URL/contact, kombinasi, dan suspicious naming. Hasil candidate diurutkan berdasarkan skor.
- `sample:negative` mengambil maksimal `NEGATIVE_SAMPLE_SIZE` record berskor `< 20` menggunakan seeded reservoir sampling.
- `stats` menyimpan jumlah source/candidate/duplikat, rata-rata panjang teks, dan signal teratas.

Untuk menjalankan semua tahap file lokal sekaligus:

```bash
npm run dataset -- pipeline
```

Urutannya: import → combine YouTube → normalize → dedupe → candidate detection → merge → stats → export. Command ini **tidak** menjalankan discovery atau collection YouTube sehingga tidak memakai API quota.

## Output

```text
data/
  input/       video IDs, mapping, dan file download manual
  raw/         hasil YouTube dan import yang belum dinormalisasi
  normalized/ hasil normalisasi dan deduplikasi
  merged/     dataset source-tagged setelah candidate scoring
  candidates/ candidate terurut dan sample negatif
  reports/    laporan deduplikasi dan stats.json
  final/      dataset.csv dan dataset.json
```

CSV final memuat `id`, `text`, `normalizedText`, `source`, `sourceDataset`, `videoId`, `publishedAt`, `label`, `candidateScore`, `isCandidate`, dan `matchedSignals`. File dataset di-ignore oleh Git; hanya placeholder, `videos.txt`, dan config mapping yang dilacak.

## Validasi developer

```bash
npm run typecheck
npm run lint
npm test
npm run build
```

CSV dibaca/ditulis secara streaming dan JSON dataset ditulis secara streaming. Transformasi utama tetap in-memory agar implementasi V1 sederhana; 100k record adalah target aman, sedangkan kebutuhan yang konsisten jauh di atas beberapa ratus ribu record menjadi pemicu untuk pipeline streaming end-to-end atau storage lokal.

## Kebijakan data

Gunakan hanya data yang secara hukum dan kebijakan platform boleh dipakai. Pastikan lisensi, attribution, retention, privasi, dan redistribusi setiap dataset diperiksa oleh pengguna. Collector tidak menyimpan nama author, handle, URL channel, isi bio, atau profile image. Penulis dicatat sebagai `authorKey`, yaitu hash ber-salt dari ID akun, ditambah fitur akun yang tidak mengidentifikasi (umur akun, jumlah follower, bentuk handle). Ini diperlukan untuk segmen yang tidak bisa dilabeli dari teks saja, seperti buzzer dan black campaign.

Salt ada di `data/private/author-salt.txt`. Salin file itu ke setiap mesin yang ikut mengumpulkan data agar akun yang sama mendapat kunci yang sama, dan jangan bagikan bersama dataset. Pseudonimisasi mengurangi risiko privasi tetapi tidak menghapusnya. Jangan commit dataset besar, `data/private/`, atau `.env`.
