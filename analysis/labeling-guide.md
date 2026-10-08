# Panduan pelabelan

Dipakai untuk melabeli `data/corpus/annotation-sample.csv`. Label bersifat **multi-label** (pisahkan dengan `|`) dan dinilai pada **pesan**, dengan teks induk sebagai konteks.

## Label

| Label | Pakai bila |
|---|---|
| `JUDOL_PROMO` | Mempromosikan situs, brand, atau permainan judi (slot, togel, toto, live draw). Termasuk testimoni palsu ("berkat X88 bisa beli motor"), nama brand yang dipecah spasi, dan ajakan "cek bio" atau "chat WA". |
| `JUDOL_DISKUSI` | Membicarakan judi secara kritis, berita, atau korban. Bukan ajakan bermain. |
| `JUDOL_PARTISIPASI` | Pesan peserta yang ikut berjudi atau membahas hasil taruhannya sendiri, terutama di chat siaran langsung togel ("jp 20 juta", "HK lotto", "bandar ga bisa bayar"). Bukan promosi dan bukan kritik. |
| `SARA` | Merendahkan orang **karena** suku, agama, ras, asal negara atau daerah, atau orientasinya: julukan penghinaan untuk kelompok ("malaydesh", "indon", "aseng", "kafir" sebagai makian, "monyet" untuk orang Papua, "yaman" sebagai ejekan asal-usul), generalisasi negatif ("orang X itu penipu"), ajakan mengusir atau melarang kelompok. **Bukan**: membahas agama atau suku tanpa merendahkan, kritik pada tokoh atau ormas agama, perdebatan ajaran, kritik pada negara atau pemerintah asing tanpa menyerang bangsanya. Julukan politik ("kadrun", "cebong", "termul", "zionis") masuk `TOXIC`. |
| `TOXIC` | Hinaan, umpatan, pelecehan, atau body shaming yang ditujukan pada orang. |
| `KEKERASAN` | Ajakan, ancaman, atau harapan agar orang atau kelompok disakiti, dibunuh, atau hartanya dirusak **di luar jalur hukum**: "nepalkan", "bakar", "gantung di Monas", "tembak di tempat", "culik", "habisi", "musnahkan". **Bukan**: kiasan debat atau dukungan ("hajar bang", "sikat", "ganyang" sebagai slogan, "bantai argumennya"), dan bukan tuntutan hukuman mati lewat hukum (itu `HUKUMAN_MATI`). |
| `HUKUMAN_MATI` | Dukungan atau tuntutan hukuman mati lewat jalur hukum: "hukum mati koruptor", "sahkan UU hukuman mati", "pelakunya harus dihukum mati". Ini sikap soal hukuman, bukan ancaman. Bila caranya di luar hukum ("gantung di alun-alun", "tembak di tempat"), pakai `KEKERASAN`. |
| `SCAM` | Penipuan: pinjol ilegal, investasi bodong, giveaway palsu, CS palsu, permintaan OTP atau data, pengalihan kontak untuk uang. |
| `PORNO_SPAM` | Ajakan atau promosi seksual (open BO, VCS, link "video viral"). |
| `TUDUHAN` | Menyatakan **sebagai fakta** bahwa orang, instansi, atau kelompok yang **disebut atau jelas dimaksud** melakukan kejahatan atau pelanggaran serius **tertentu** (korupsi, suap, ijazah palsu, curang pemilu, makar, antek asing atau PKI, pembunuhan), tanpa bukti di pesan itu. **Bukan**: kritik umum tanpa sasaran ("pejabat korup semua", "negeri maling"), penilaian kinerja atau sifat ("gagal", "pembohong"), pertanyaan atau keraguan ("ijazahnya mana?"), dan tuntutan proses hukum tanpa menyatakan kesalahannya ("tangkap X", "adili X"). Kebenarannya tidak dinilai di sini. |
| `TEMPLAT` | Pesan tampak salinan templat atau slogan yang sama (lihat `cluster_size` dan `cluster_authors`), tanpa isi lain yang melanggar. Menandai kandidat buzzer, bukan vonis. |
| `IKLAN` | Iklan atau promosi biasa yang bukan judi dan bukan penipuan: jual barang, jasa, tautan afiliasi, lowongan, ajakan bisnis. Bila ada tanda penipuan, pakai `SCAM`. |
| `NONE` | Tidak ada yang di atas. Termasuk opini keras, kritik pemerintah, candaan, dan pertanyaan. |
| `UNCERTAIN` | Tidak bisa diputuskan dari pesan dan konteksnya. Wajib diberi catatan singkat. |

Kepercayaan: `high`, `medium`, atau `low`.

## Aturan penting

1. **Kritik dan opini keras bukan pelanggaran.** "Pemerintah gagal total" adalah `NONE`. Hinaan ke orangnya ("dungu") adalah `TOXIC`.
2. **Memuji tidak otomatis aman.** Pujian berulang dari banyak akun adalah `TEMPLAT`.
3. **`TEMPLAT` bukan buzzer.** Warga sering menyalin komentar populer. Label ini hanya menandai bahwa teksnya berulang.
4. **`TUDUHAN` bukan `HOAKS`.** Kebenaran tidak bisa dinilai dari satu pesan.
5. **Kutipan atau pemberitaan** tentang ujaran kebencian atau judi adalah `NONE` atau `JUDOL_DISKUSI`, bukan pelanggarannya.
6. **Iklan biasa bukan `SCAM`.** Jual barang, jasa, atau tautan afiliasi adalah `IKLAN`. `SCAM` hanya bila ada tanda penipuan: janji uang, permintaan OTP atau data, pengalihan kontak untuk uang.
7. **Ragu antara dua label:** beri keduanya hanya bila keduanya jelas; kalau tidak, `UNCERTAIN`.
8. Konteks tidak ada (balasan pendek tanpa induk): pilih `UNCERTAIN` bukan menebak.

## Sumber label

Label dari AI disimpan di `data/corpus/labels-ai.jsonl` dengan `label_source: "ai"`. **Jangan campur dengan label manusia.** Set validasi dan test harus dicek manusia sebelum dipakai mengukur apa pun.
