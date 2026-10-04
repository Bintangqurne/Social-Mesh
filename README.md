# Judol Dataset Builder

CLI TypeScript untuk mengumpulkan dan menyiapkan dataset teks berbahasa Indonesia bagi riset deteksi promosi judi online. V1 hanya menangani discovery, collection, import file lokal, normalisasi, deduplikasi, candidate prioritization, statistik, dan export. Project ini tidak berisi model ML/LLM, dashboard, moderasi otomatis, atau production deployment.

`candidate` bukan ground truth `JUDOL_PROMOTION`. Skor hanya membantu menentukan urutan manual annotation. Teks diskusi, kritik, berita, dan hard negatives tetap dipertahankan.

## Persyaratan dan setup

- Node.js 20.6 atau lebih baru
- npm

```bash
npm install
cp .env.example .env
```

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

Collector membaca `data/raw/youtube/live-with-chat.json`; command ini tidak menjalankan discovery ulang dan tidak meminta `authorDetails`.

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

Collector menyimpan ID message, ID video/live-chat, teks, tipe event, dan timestamp. Nama author, channel author, URL, serta profile image tidak diminta atau disimpan.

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

Runner hanya memilih video yang belum selesai pada checkpoint news-channel, menyimpan checkpoint setelah setiap tahap, dan menulis hasil ke format raw yang sama. Field identitas penulis dari library upstream (nama, channel ID, dan foto) sengaja tidak disimpan. Livestream aktif dibatasi 120 detik per eksekusi; replay chat yang tersedia dibaca sampai selesai.

## Threads post/reply collector

Collector Python di `references/threads-collector/` memakai sesi browser lokal untuk membaca post publik dan respons pagination reply dari web Threads. Ia tidak melakukan post, like, follow, atau DM. Nama akun, handle, foto, bio, dan field profil lain tidak disimpan.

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

Gunakan `--until-end` untuk mengumpulkan hingga livestream berakhir. Test Python menulis setiap chat baru seketika ke `data/raw/tiktok/<roomId>-<timestamp>.csv` dan `.jsonl`. JSON Lines dipakai agar satu record JSON dapat di-append dan di-flush saat chat diterima, sehingga chat yang sudah tertangkap tidak hilang bila proses dihentikan. Kedua file memuat teks, ID pesan, room ID, waktu, URL LIVE, dan provenance `source: tiktok`; informasi akun/pengirim tidak disimpan.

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

Gunakan hanya data yang secara hukum dan kebijakan platform boleh dipakai. Pastikan lisensi, attribution, retention, privasi, dan redistribusi setiap dataset diperiksa oleh pengguna. Collector sengaja tidak menyimpan nama author, URL channel, atau profile image karena tidak diperlukan untuk tujuan teks. Jangan commit dataset besar atau `.env`.
