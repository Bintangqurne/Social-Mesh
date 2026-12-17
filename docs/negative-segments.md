# Parameter untuk segmen konten negatif

Dokumen ini menjelaskan parameter apa yang dibutuhkan untuk melabeli tiap segmen negatif (judol, buzzer, black campaign, SARA, dan lainnya), dari mana parameter itu didapat, dan mana yang sudah ditangkap collector.

Judol bisa dilabeli dari teks saja. Buzzer dan black campaign tidak: satu komentar tidak pernah cukup, buktinya ada di akun, pola perilaku, dan koordinasi antar akun.

## 1. Unit label berbeda per segmen

| Segmen | Dilabeli pada | Alasan |
|---|---|---|
| Judol, SARA/rasis, toxic, scam, spam pornografi, hasutan | Pesan | Buktinya ada di teks |
| Buzzer | Akun dan klaster akun | Buktinya pola perilaku, bukan isi satu komentar |
| Black campaign, hoaks | Pesan (klaim) dan narasi | Butuh target, klaim, dan status kebenaran |

Dataset karena itu terdiri dari tiga tabel:

- `messages`: satu baris per pesan, label multi-label.
- `accounts`: satu baris per `authorKey`.
- `clusters`: satu baris per narasi atau kelompok koordinasi.

## 2. Lima lapis parameter

Kolom **Status** menunjukkan keadaan saat ini: *ditangkap* berarti collector sudah menyimpannya, *turunan* berarti dihitung nanti dari data mentah, *manual* berarti diisi annotator.

### L1 — Konten (per pesan)

| Parameter | Status |
|---|---|
| `text`, `lang`, `publishedAt` | ditangkap |
| `hashtags`, `urls`, `media` | ditangkap (X) |
| `mentionKeys` (akun yang disebut, di-hash) | ditangkap (X) |
| `clientSource` (aplikasi pengirim) | ditangkap sebagian (X): terisi pada sekitar 45% balasan yang diambil dari halaman detail post, kosong pada hasil pencarian (dicek 2026-10-05) |
| Panjang teks, rasio huruf kapital, jumlah emoji dan tanda seru | turunan |
| Obfuscation: leetspeak, huruf dipisah spasi, font unicode, homoglyph, zero-width | turunan (sebagian ada di `src/processing/normalize.ts`) |

### L2 — Akun (snapshot per `authorKey`)

| Parameter | Status |
|---|---|
| `accountCreatedAt` dan `accountAgeDaysAtPost` (umur akun saat pesan ditulis) | ditangkap (X, YouTube API dengan `--authors`) |
| `followersCount`, `followingCount` | ditangkap (X, TikTok); YouTube memakai `subscriberCount` |
| `postsCount`, `likesCount`, `mediaCount`, `listedCount` | ditangkap (X); YouTube memakai `videoCount`, `viewCount` |
| `isVerified`, `verifiedType` | ditangkap (X, Threads, YouTube live chat, TikTok) |
| `hasDefaultAvatar`, `isPrivate`, `hasLocation` | ditangkap (X); `isPrivate` juga Threads |
| `hasBio`, `bioLength`, `bioHasUrl`, `bioUrlDomain`, `bioHasBrandPattern` | ditangkap (X); `hasBio` juga YouTube API dan TikTok |
| `handleLength`, `handleDigitRatio`, `handleTrailingDigits`, `handleHasBrandPattern` | ditangkap (X, Threads, TikTok) |
| `displayNameHasBrandPattern` | ditangkap (X, YouTube, TikTok) |
| Peran di live chat: owner, moderator, member | ditangkap (YouTube live chat, TikTok) |
| Rasio follower/following | turunan |

### L3 — Perilaku (per akun, dihitung dari dataset)

Sudah dihitung: burst 5 menit, jeda antar pesan dan variasinya, entropi jam, `duplicate_ratio`, rasio reply dan URL (`analysis/build_corpus.py`, di `accounts.jsonl`); porsi pesan di satu post (`top_thread_share`, pengganti awal `targetConcentration`), jeda membalas pesan induk (`median_reply_seconds`, `fast_reply_share`), dan diam lama lalu aktif mendadak (`longest_silence_days`, `burst_after_silence`) (`analysis/buzzer_features.py`). Belum: burst 1 menit, jeda tidur, rasio repost, konsentrasi per hashtag atau tokoh.

- Pesan per hari; burst maksimum per 1 dan 5 menit.
- Median jeda antar pesan dan koefisien variasinya. Jeda yang terlalu teratur mengarah ke otomasi.
- Entropi jam aktif dan ada tidaknya jeda tidur.
- `duplicateRatio`: porsi pesan sendiri yang sama atau hampir sama.
- Rasio reply, dan rasio repost terhadap konten asli.
- `targetConcentration`: porsi aktivitas pada satu target, hashtag, atau topik.
- `replyLatency`: jeda dari post induk terbit sampai akun ini berkomentar.
- Dormansi lalu aktif mendadak, yang mengarah ke akun bekas atau dibeli.

### L4 — Jaringan dan koordinasi (per klaster)

Sudah dihitung: klaster teks berulang (`clusters.jsonl`), kelompok akun yang berbagi >= 3 klaster dan lonjakan tanggal buat akun (`analysis/discover_patterns.py`), serta di `analysis/buzzer_features.py`: co-text dalam 1 jam pada >= 2 teks berbeda, co-target (membalas post yang sama dalam 5 menit di >= 3 post berbeda), komunitas akun dari dua hubungan itu, dan homogenitasnya (porsi akun dibuat di minggu yang sama, avatar bawaan, median follower). co-hashtag (tagar sama dalam 1 jam, pada >= 3 hari berbeda) dan co-URL (link sama dalam 1 jam, >= 2 link, tanpa t.co dan link platform). Belum: co-repost (repost tidak dikumpulkan).

- **Co-text**: teks hampir sama dari akun berbeda dalam satu jendela waktu. Catat ukuran klaster, jumlah akun unik, rentang waktu.
- **Co-URL dan co-hashtag**: URL atau set hashtag sama dari banyak akun.
- **Co-target**: kelompok akun yang berulang kali muncul di post yang sama.
- **Co-repost**: repost post yang sama dalam hitungan detik.
- **Sinkronisasi waktu**: lonjakan pesan per menit pada satu post.
- **Klaster tanggal buat akun**: banyak peserta dibuat pada hari atau minggu yang sama.
- **Homogenitas klaster**: semua follower rendah, avatar default, pola handle sama.

### L5 — Konteks

| Parameter | Status |
|---|---|
| `recordType`, `parentId`/`parentPostId`, `replyLevel` | ditangkap |
| `conversationId`, `inReplyToAuthorKey` | ditangkap (X) |
| Engagement: like, reply, repost, quote, view | ditangkap (X, Threads; YouTube hanya like dan jumlah balasan) |
| `creatorHearted` (komentar diberi hati oleh pemilik video) | ditangkap (YouTube tanpa API) |
| Teks pesan induk | turunan (join lewat `parentId`) |
| Topik dan jenis post induk; entitas target | manual atau turunan |
| Kedekatan waktu dengan peristiwa (pemilu, masa tenang, kebijakan baru) | turunan |

## 3. Parameter per segmen

### 3.1 Judol

Unit: pesan. Label tetap `JUDOL_PROMOTION`, `JUDOL_DISCUSSION`, `UNCERTAIN`, `NON_JUDOL`.

- **Sudah ada** di `src/detector/judol-signals.ts`: istilah judi, transaksi, promosi, klaim uang, URL, pola nama brand, penalti diskusi anti-judi.
- **Tambahan L1**: atribut `promotionStyle` (iklan langsung, testimoni palsu "berkat X88 bisa beli motor", ajakan "cek bio"); skor off-topic terhadap video.
- **Tambahan L2**: `handleHasBrandPattern`, `displayNameHasBrandPattern`, `bioHasBrandPattern`, `bioUrlDomain`, akun baru.
- **Tambahan L3/L4**: teks sama di banyak video; satu brand disebut banyak akun.

### 3.2 Buzzer

Unit: akun dan klaster. Label akun: `ORGANIC`, `SUSPECT`, `LIKELY_COORDINATED`, `AUTOMATED`, ditambah `orientation` (pro atau kontra target) dan daftar bukti.

- **Parameter inti**: seluruh L2, L3, L4.
- **L1 hanya sinyal lemah**: frasa template, slogan berulang, keragaman kata rendah.
- **Aturan**: opini politik keras bukan buzzer, dan buzzer juga bisa memuji. `LIKELY_COORDINATED` wajib didukung bukti dari minimal dua keluarga berbeda, misalnya co-text ditambah klaster tanggal buat akun.
- **Hard negative**: fans organik, akun aktivis, akun media yang memang sering posting.

### 3.3 Black campaign

Unit: pesan (klaim) dan narasi. Label: `BLACK_CAMPAIGN`, `NEGATIVE_CAMPAIGN`, `CRITICISM_OPINION`, `UNCERTAIN`.

- `targetEntity` dan `targetType`: kandidat, partai, pejabat, brand atau kompetitor.
- `hasAccusation` dan `claimType`: korupsi, identitas SARA, skandal moral, kesehatan, kriminal, ijazah, dan sejenisnya.
- `evidencePresent` dan domain sumber.
- `verifiability`: terbukti salah, tidak terverifikasi, atau terbukti benar. Dicek manual ke Cekfakta, Turnbackhoax, atau Kominfo.
- Perangkat framing: insinuasi ("katanya", "konon"), pertanyaan retoris, "viralkan sebelum dihapus".
- Ajakan (jangan pilih, boikot) dan indikasi media dimanipulasi.
- Konteks waktu pemilu, `narrativeId`, akun penyebar pertama.
- Seluruh L4, untuk tahu apakah narasinya didorong klaster.

Pembeda kunci: kritik berbasis fakta adalah `NEGATIVE_CAMPAIGN`, tuduhan palsu atau tak terverifikasi adalah `BLACK_CAMPAIGN`. Yang membedakan adalah `verifiability`, bukan kasarnya bahasa.

### 3.4 Rasis, SARA, ujaran kebencian

Unit: pesan dengan konteks thread. Skema diselaraskan dengan dataset `indotoxic2024` di `data/input/dataset.config.json`.

- `targetCategory`: suku atau etnis, agama, ras, antargolongan, gender, orientasi, disabilitas, asal daerah.
- `targetGroup` spesifik dan `targetScope` (individu atau kelompok).
- Leksikon slur per kelompok, termasuk ejaan tersamar.
- Dehumanisasi, stereotip atau generalisasi ("semua X itu…"), ajakan mengusir atau kekerasan.
- `strength` (lemah, sedang, kuat) dan `explicitness` (eksplisit, implisit).
- Flag konteks, yang menentukan hard negative: mengutip atau memberitakan, counter-speech, candaan dalam kelompok sendiri, sarkasme.
- Teks pesan induk wajib ditampilkan ke annotator.

### 3.5 Toxic, pelecehan, perundungan

Unit: pesan.

- Profanitas, hinaan ke orang, ancaman, body shaming, pelecehan seksual.
- Pola doxxing: nomor HP, NIK, alamat.
- Dogpiling: banyak akun menyerang satu pengguna dalam jendela singkat (L4, lewat `inReplyToAuthorKey`).

### 3.6 Hoaks dan disinformasi

Unit: klaim.

- Ada klaim faktual, `verifiability`, kecocokan dengan cek fakta.
- Kredibilitas domain sumber, penanda sensasional, topik (kesehatan, bencana, politik).

### 3.7 Scam, penipuan, phishing (non-judol)

Unit: pesan dan akun.

- Jenis: pinjol ilegal, investasi bodong, giveaway palsu, lowongan palsu, CS palsu yang membalas keluhan dengan `wa.me`.
- Pengalihan kontak, urgensi, janji hadiah, permintaan OTP atau data pribadi.
- L2: nama tampilan mirip brand tetapi tidak terverifikasi; akun baru.

### 3.8 Spam pornografi dan prostitusi online

Unit: pesan.

- Kata kunci (open BO, VCS), pengalihan kontak, link "video viral", ciri akun L2.

### 3.9 Hasutan kekerasan dan ancaman

Unit: pesan.

- Ajakan kekerasan, target, tingkat kesegeraan, kaitan dengan peristiwa.

## 4. Ketersediaan parameter akun per platform

| Parameter | X | Threads | YouTube API | YouTube tanpa API | TikTok LIVE |
|---|---|---|---|---|---|
| `authorKey` | ya | ya | ya | ya | ya |
| Tanggal buat akun | ya | tidak | ya, dengan `--authors` | tidak | tidak (TikTok tidak mengirimnya di event chat, dicek 2026-10-05) |
| Follower / following | ya | tidak | subscriber (bisa disembunyikan) | tidak | ya |
| Jumlah post | ya | tidak | jumlah video | tidak | tidak |
| Verified | ya | ya | hanya live chat | hanya live chat (badge) | ya |
| Avatar default | ya | tidak | tidak | tidak | tidak |
| Fitur bio | ya | tidak | ada/tidak | tidak | ada/tidak |
| Bentuk handle | ya | ya | tidak | tidak | ya |
| Aplikasi pengirim | sebagian (hanya balasan) | tidak | tidak | tidak | tidak |

Untuk platform tanpa tanggal buat akun, pakai proksi `firstSeenAt`: pertama kali `authorKey` muncul di dataset. X adalah sumber terkuat untuk buzzer dan black campaign.

## 5. Pseudonim akun

- `authorKey = HMAC-SHA256(salt, "<platform>:<userId>")`, dipotong 20 karakter hex.
- Implementasi: `references/shared/author_key.py` (Python) dan `src/utils/author-key.ts` (TypeScript). Keduanya menghasilkan kunci yang sama untuk akun yang sama.
- Salt disimpan di `data/private/author-salt.txt` dan dibuat otomatis saat pertama dipakai. Folder ini tidak dilacak Git.
- **Salt harus sama di semua mesin.** Salin `author-salt.txt` dari mesin pertama ke mesin lain sebelum scraping, kalau tidak akun yang sama akan mendapat kunci berbeda.
- Username, nama tampilan, isi bio, dan foto tidak disimpan. Yang disimpan hanya fitur bentuknya (panjang, rasio angka, pola brand).
- `sourceUrl` pada record Threads disimpan tanpa handle (`/@_/post/KODE`). Daftar input `data/input/threads-posts.txt` dan `data/raw/threads/progress.json` masih memuat URL asli karena dipakai untuk melanjutkan koleksi; jangan ikut dibagikan.
- `handleHasBrandPattern` adalah sinyal lemah: `elisabet99` cocok sama seperti `rajabet88`.
- Kunci tidak bisa dibalik menjadi ID akun. Karena itu snapshot channel YouTube hanya bisa diambil saat koleksi (`collect:videos -- --authors`), tidak bisa disusulkan dari data yang sudah tersimpan.

Pseudonimisasi mengurangi risiko privasi tetapi tidak menghapusnya. Jangan bagikan salt bersama dataset.

## 6. Ambang awal

Angka berikut adalah titik awal yang belum divalidasi. Kalibrasi ulang setelah ada sampel berlabel.

| Sinyal | Ambang awal |
|---|---|
| Akun baru | `accountAgeDaysAtPost` < 30 |
| Co-text | ≥ 5 akun berbeda, kemiripan n-gram ≥ 0,8, dalam 10 menit |
| Burst pribadi | ≥ 10 pesan dalam 5 menit |
| Duplikasi sendiri | `duplicateRatio` ≥ 0,5 dengan minimal 10 pesan |
| Klaster tanggal buat akun | ≥ 30% peserta dibuat dalam 7 hari yang sama |
| Following jauh di atas follower | following ≥ 20 × follower dan follower < 50 |

## 7. Data lama

Data yang dikumpulkan sebelum perubahan ini tidak punya `authorKey`. Data itu tetap bisa dipakai untuk L1, L5, dan sebagian L4 (co-text dan sinkronisasi waktu). Untuk L2 dan L3 perlu scraping ulang.

## 8. Belum dikerjakan

- Sisa fitur L3 dan L4 yang disebut di atas (co-repost, jeda tidur, konsentrasi per tokoh).
- Model buzzer baru tahap awal (`analysis/train_buzzer.py`): 276 akun berlabel dari satu penilai, hampir semuanya X. Perlu penilai kedua, kappa, dan ronde sampel yang memuat anggota komunitas (`next-round-candidates.csv`).
- Skema label akun di web masih judol / buzzer / normal / buang / ragu ditambah jenis bukti; `orientation` (pro atau kontra target) belum ditanyakan.
- Sumber `threads` dan `x` belum masuk pipeline TypeScript (`datasetSources` di `src/datasets/dataset.types.ts`).
- Detektor selain judol.
