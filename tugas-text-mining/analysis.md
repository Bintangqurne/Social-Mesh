# Paragraf analisis untuk notebook (dimasukkan oleh build_notebook.py di bawah output yang bersangkutan)

## label
**Analisis distribusi label dan kesepakatan penilai:**
- Data latih (965 akun) didominasi `normal` (353) dan `buzzer` (266). Sebanyak **211 akun (22%) tetap `ragu`**, artinya
  menentukan buzzer dari teks memang sulit bahkan bagi manusia. Untuk klasifikasi biner tersisa 619 akun (43% buzzer), cukup seimbang.
- Data uji gold lebih sedikit buzzer (26 dari 89 akun yang disepakati, 29%) karena akunnya diambil acak dari semua kelompok skor,
  bukan dari kandidat. Ini lebih mirip kondisi nyata.
- **Kappa A–B = 0,595** (kesepakatan *sedang*, batas atas kategori 0,41–0,60 menurut Landis & Koch). Perbedaan terbesar: 17 akun dinilai
  `normal` oleh A tetapi `buzzer` oleh B, dan 11 akun `ragu` oleh A tetapi `buzzer` oleh B. B lebih mudah menyebut buzzer daripada A.
  Karena itu evaluasi utama hanya memakai akun yang disepakati keduanya, dan bagian 7.5 menguji pengaruh pilihan penilai.
- Label latih sebagian besar dari satu penilai (825 akun); 140 akun yang semula `ragu` diisi dari penilai lain. Ini keterbatasan
  yang perlu diingat saat membaca hasil validasi silang.

## aktivitas
**Analisis aktivitas dan panjang pesan:**
- Jumlah pesan per akun **tidak membedakan** buzzer dan normal (median 7 vs 8 pesan), begitu pula panjang pesan (14 vs 13 kata) dan
  porsi balasan (67% vs 70%). Buzzer di data ini bukan akun yang paling banyak bicara.
- Akun `judol` sangat berbeda: pesannya panjang (median 29 kata, berisi daftar angka togel dan link) dan hampir tidak pernah membalas
  (3%), karena hanya memposting iklan. Akun `buang` justru sangat pendek (median 4 kata).
- Kesimpulan: pembeda buzzer harus dicari pada **isi** dan **pola**, bukan volume.

## perilaku
**Analisis fitur perilaku dan jaringan:**
- **Duplikasi** adalah pembeda paling jelas: median `duplicate_ratio` buzzer 0,40, sedangkan normal 0. Kuartil atas `coord_share`
  (teks yang juga diposting ≥10 akun) hanya tinggi pada buzzer.
- Akun buzzer **lebih muda** (median umur termuda 337 hari vs 918 hari) dan **jauh lebih sedikit pengikut** (median 14,5 vs 688,5).
  Pola ini juga ada pada akun judol, jadi umur dan pengikut saja tidak cukup untuk membedakan buzzer dari judol.
- `hour_entropy` buzzer lebih rendah (1,58 vs 2,32): buzzer aktif pada rentang jam yang lebih sempit.
- `co_thread_partners` (berapa akun lain yang berulang kali membalas post yang sama dalam 5 menit) bernilai positif hanya pada
  sebagian buzzer; normal dan judol hampir selalu 0. Ini jejak koordinasi jaringan.

## waktu
**Analisis pola waktu:**
- Pesan buzzer memuncak tajam pada **pukul 11, 15, dan 19–20 WIB**, sedangkan akun normal tersebar lebih rata sepanjang siang dan
  malam. Lonjakan di jam tertentu cocok dengan pola posting terjadwal atau "jam kerja" kampanye.
- Buzzer paling jarang aktif pada dini hari (00–04), lebih jarang daripada akun normal.
- Pesan buzzer yang diposting **di thread yang sama pada menit yang sama** dengan akun lain di data ini: 1,9%, enam kali lipat
  akun normal (0,3%). Angkanya kecil karena data ini hanya sampel akun, tetapi arahnya konsisten dengan koordinasi.

## tagar
**Analisis tagar dan tautan:**
- Tagar buzzer terbagi dua jenis kampanye. Pertama, **promosi komersial** (`#ItsFEnomenal`, `#GalaxyS26`, `#TheNewGalaxyS26FExShopee`).
  Kedua, **dukungan pemerintah** (`#TerimakasihPakBowo`, `#PrabowoSubianto`, `#KabinetMerahPutih`).
- Tagar akun normal banyak berupa **protes** (`#KawalPutusanMK`, `#TolakPolitikDinasti`, `#PeringatanDarurat`) dan akun berita
  (`#BeritaSatu`, `#EnergyToday`). Tagar judol semuanya iklan togel dan slot.
- Buzzer memakai rata-rata 1,46 tagar per pesan, hampir dua kali akun normal (0,83). Judol paling banyak (3,05). Sebaliknya, buzzer
  justru lebih jarang menyertakan tautan (26%) dibanding normal (37%) dan judol (64%).

## kata
**Analisis kata dominan:**
1. **Kata yang sering muncul tumpang tindih.** `indonesia`, `presiden`, `rakyat`, dan `prabowo` muncul di buzzer dan normal, jadi
   frekuensi mentah tidak cukup.
2. **Log-odds lebih membedakan.** Kata khas buzzer hampir semuanya potongan **slogan dan tagar kampanye** (`itsfenomenal`, `galaxy`,
   `fancam`, `terimakasihpakbowo`, `ekonomikuat`, `jagaindonesia`). Kata khas normal adalah **bahasa percakapan dan kritik**
   (`mulyono`, `ngik`, `bang`, `kak`, `wkwkwk`, `gitu`, `pemberontak`) serta nama akun berita.
3. **Word cloud judol** didominasi istilah togel (`result`, `pasaran`, `shio`, `toto`, `togel`) dan tanggal, sangat berbeda dari dua
   kelas lain. Karena itu judol dipisahkan sebagai label sendiri.

## slang
**Analisis kata tidak baku:** 3,3% token adalah singkatan atau slang yang ada di kamus, dengan `yg` (1.827 kali), `gak`, `aja`, dan
`ga` yang paling sering. Porsinya kecil, tetapi tanpa normalisasi `gak`, `ga`, `nggak`, dan `tdk` akan menjadi empat fitur
berbeda untuk satu makna (*tidak*). Kata negasi ini penting karena kritik banyak memakainya. Kamus yang sama dipakai di bagian 4.

## ringkasan_eda
### 3.9 Ringkasan Temuan EDA
1. **Label:** 22% akun latih `ragu` dan kappa gold hanya 0,595, jadi label buzzer sendiri tidak pasti.
2. **Volume tidak membedakan:** buzzer dan normal sama aktif dan sama panjang pesannya.
3. **Duplikasi dan koordinasi membedakan:** teks berulang, teks yang diposting banyak akun, dan akun yang berulang kali muncul
   bersama di thread yang sama.
4. **Profil:** buzzer lebih muda, sedikit pengikut, dan aktif di jam sempit dengan lonjakan di jam tertentu.
5. **Isi teks:** buzzer memakai slogan dan tagar kampanye (komersial dan pro-pemerintah); normal memakai bahasa percakapan dan kritik.
6. **Perlu preprocessing khusus bahasa Indonesia:** slang, tagar, dan emoji.

## preprocessing
**Analisis hasil preprocessing:**
- Jumlah token turun **43,4%** (350.054 → 198.018) dan kosakata turun **56,8%** (45.599 → 19.697). Normalisasi slang dan stemming
  menggabungkan banyak variasi kata menjadi satu bentuk dasar.
- Stemming dengan *cache* hanya perlu dijalankan sekali per kata unik (23.455 kata), sehingga seluruh preprocessing selesai dalam
  beberapa detik.
- Contoh tahap demi tahap menunjukkan dua keputusan penting: negasi `tidak` tetap ada setelah stopword removal, dan tagar disimpan
  utuh sebagai `tag_...` tanpa di-stem.
- 976 pesan (5%) menjadi kosong setelah preprocessing karena hanya berisi mention, tautan, atau emoji. Pesan ini tidak dibuang:
  di tingkat akun, pesan kosong tidak menambah kata, tetapi tetap dihitung di fitur gaya (porsi tautan dan emoji).

## fitur_teks
**Analisis fitur teks buatan:**
- **Kemiripan antarpesan** sangat membedakan: median `kemiripan_diri` buzzer 0,18, normal hanya 0,02. Buzzer mengulang narasi yang
  sama dengan sedikit variasi, sedangkan akun normal membahas hal berbeda tiap pesan. Judol paling tinggi (0,46) karena iklannya
  template.
- **Keragaman kata** buzzer lebih rendah (0,59 vs 0,78), konsisten dengan narasi berulang.
- **Tagar per pesan:** median buzzer 0,77, normal 0,03.

## chi2
**Analisis chi-square:**
- Term dengan chi-square tertinggi justru kebanyakan **khas normal** (`orang`, `pakai`, `tidak`, `jokowi`, `mulyono`, `rezim`). Kata
  percakapan dan kritik ini dipakai oleh banyak akun normal (misalnya `orang` di 45,6% akun normal, hanya 10,2% akun buzzer).
- Term khas buzzer skornya lebih kecil karena tiap kampanye hanya dipakai **sebagian** buzzer: `tag_itsfenomenal` (promosi ponsel),
  `pertamina`, `umkm`, `tag_terimakasihpakbowo`, `komitmen`, `mari dukung`, `mantap`. Pola bahasanya ajakan dan pujian.
- Beberapa bigram tagar protes (`tag_peringatandarurat tag_indonesiagelap`) juga condong ke buzzer: rangkaian tagar protes yang
  disalin persis kadang dinilai sebagai kampanye terkoordinasi.

## topik
**Analisis topik (NMF):** delapan topik di pesan buzzer membentuk tiga kelompok narasi.
1. **Pujian kebijakan dan lembaga pemerintah:** ekonomi dan hilirisasi (topik 1), terima kasih kepada Presiden dan kabinet (2),
   Pertamina/BBM/UMKM (3), TNI (4), program Makan Bergizi Gratis (7), serta ajakan umum "dukung kebijakan, jaga situasi, bijak
   bermedia" (8). Topik 8 terbesar (944 pesan unik, 128 akun).
2. **Kampanye pemilu:** pasangan Anies–Muhaimin 2024 (topik 5).
3. **Rangkaian tagar protes** (topik 6), dengan pesan unik paling sedikit (86), karena isinya hampir sama persis.

Topik muncul dari ratusan pesan unik yang ditulis puluhan akun dengan kata kunci yang seragam. Inilah ciri kampanye: banyak akun
membawa satu pesan inti.

## narasi
**Analisis narasi kembar:**
- Ada 89 teks (setelah preprocessing) yang dipakai **≥3 akun berbeda**, totalnya 931 pesan. Narasi terbesar dipakai 23 akun.
- 11,0% pesan buzzer termasuk narasi kembar, delapan kali pesan normal (1,4%).
- Temuan penting: narasi kembar terbesar adalah **rangkaian tagar protes** (`#TolakRUUTNI`, `#KawalPutusanMK`, `BATALKAN BUKAN TUNDA`),
  dan kebanyakan akunnya dilabeli `ragu`. Penilai sulit memutuskan apakah ini aktivisme organik (warga menyalin seruan) atau buzzer.
  Ini batas utama definisi buzzer berbasis "teks seragam": **koordinasi tidak selalu berarti akun bayaran**.

## cv
**Analisis validasi silang:**
- Tuning menunjukkan model TF-IDF butuh regularisasi lemah (C = 10, karena fitur teks banyak tetapi masing-masing lemah), sedangkan
  model perilaku butuh regularisasi kuat (C = 0,1). Naive Bayes terbaik dengan alpha = 0,1.
- Semua model jauh di atas pembanding acak (0,430) dan aturan sederhana `coord_share` (0,545).
- Tiga model teratas hampir sama: perilaku M4 0,922, gabungan M5 0,921, teks M2 0,912. Selisih di bawah 0,01 tidak berarti pada 619
  akun. Aturan pemilihan (PR-AUC tertinggi) memilih **M4**, dan pilihan ini dikunci **sebelum** melihat data uji.

## uji
**Analisis hasil pada data uji gold:**
- Model terpilih **M4** mendapat **PR-AUC 0,833** dan ROC-AUC 0,911, jauh di atas pembanding acak 0,292. Dengan ambang 0,48, model
  menemukan **21 dari 26 buzzer** (recall 0,81), dan 21 dari 33 akun yang ditandai memang buzzer (presisi 0,64).
- **Temuan terpenting:** model berbasis teks lebih tahan di data baru. M3 (TF-IDF + fitur teks) naik dari 0,896 (validasi silang)
  menjadi **0,902** (uji), sedangkan model yang memakai fitur perilaku turun (M4: 0,922 → 0,833; M5: 0,921 → 0,842). Aturan
  `coord_share` jatuh ke tingkat acak (0,290).
- Dugaan penyebabnya: penilai data latih melihat angka perilaku seperti duplikasi dan koordinasi saat menilai, sehingga label latih
  sebagian "mengikuti" fitur itu dan validasi silang tampak terlalu bagus. Penilai gold tidak melihat angka tersebut dan hanya
  membaca teks serta profil, jadi model teks lebih sesuai dengan cara mereka menilai.
- Model terpilih tidak diganti berdasarkan hasil uji, karena memilih model dari data uji membuat angka uji tidak jujur lagi. Hasil ini
  menjadi bahan **rekomendasi**, dan diperkuat oleh perbandingan embedding di 7.6–7.8.

## ketahanan
**Analisis ketahanan:** skor model tetap sama, tetapi hasilnya berbeda besar menurut penilai acuan. PR-AUC 0,862 terhadap label B,
tetapi 0,614 terhadap label A. A lebih hati-hati (hanya 30 buzzer dari 115 akun, sedangkan B 54 dari 118), dan model lebih sejalan
dengan definisi buzzer B yang lebih longgar. Jadi **kualitas model dibatasi oleh kejelasan definisi label**. Pedoman penilaian
yang lebih tegas akan berpengaruh sama besarnya dengan model yang lebih canggih.

## interpretasi
**Analisis interpretasi (model gabungan M5):**
- **Fitur perilaku** paling berpengaruh ke arah buzzer: `co_thread_partners` (muncul bersama akun lain di thread yang sama),
  `duplicate_ratio`, `community_size`, `max_burst_5min`, dan `fast_reply_share`. Ke arah normal: `hour_entropy` (aktif di banyak jam),
  `following`, `top_thread_share`, dan `gap_variation` (jeda posting tidak teratur, seperti manusia).
- **Fitur teks buatan** `tagar_per_pesan` dan `kemiripan_diri` mendorong ke buzzer, sedangkan `keragaman_kata` mendorong ke normal.
  Ini sesuai temuan EDA.
- **Term TF-IDF** ke arah buzzer: `pertamina`, `mantap`, `tni`, `anies baswedan`. Ke arah normal: `tidak`, `orang`, `kak`, serta
  tagar dan seruan protes (`tag_tolakpolitikdinasti`, `tag_kawalputusanmk`, `batal bukan tunda`).
- Model ikut mewarisi **cara penilai menilai**: pujian kepada lembaga cenderung disebut buzzer, sedangkan seruan protes yang disalin
  cenderung normal atau ragu. Ini bukan kebenaran objektif tentang siapa yang dibayar, dan perlu disebutkan saat memakai model ini.

## kesalahan
**Analisis kesalahan:**
- **False positive (12 akun):** kebanyakan akun normal yang marah atau sinis dalam balasan politik, atau akun yang menyalin seruan
  protes (`BATALKAN BUKAN TUNDA`, `coord_share` 0,67). Sebagian punya kemiripan antarpesan tinggi (0,33–0,49), sehingga secara
  perilaku mirip buzzer.
- **False negative (5 akun):** promosi ponsel Galaxy dan pendukung pasangan capres (Anies–Muhaimin, Ganjar–Mahfud), semuanya
  dengan `coord_share` = 0. Kalimat mereka
  sedikit berbeda satu sama lain, jadi tidak terdeteksi sebagai duplikat. Isinya jelas slogan kampanye, tetapi model terpilih (M4)
  tidak membaca teks. Model teks (M3) mengenali kosakata kampanye seperti ini, sejalan dengan hasil uji di 7.4.

## embedding
**Analisis embedding:**
- **Word2Vec menangkap kedekatan makna** dari korpus sendiri: `prabowo` → `subianto`, `korupsi` → `jiwasraya`, `asabri`, `timah`
  (kasus korupsi besar), `demo` → `mahasiswa`, `ricuh`. **FastText menangkap kedekatan bentuk kata**: `korupsi` → `korup`,
  `antikorupsi`, `koruptor`. FastText juga tetap memberi vektor untuk kata salah ketik `prabowoo` (terdekat: `prabowo`), sedangkan
  Word2Vec tidak punya vektor untuk kata itu.
- **t-SNE:** di semua representasi, akun `judol` membentuk kelompok sendiri yang rapat, karena teks iklannya sangat seragam. Akun
  `normal` mengumpul di satu awan besar di tengah, sedangkan akun `buzzer` membentuk **banyak kelompok kecil di pinggir**. Setiap
  kelompok kecil kira-kira satu kampanye, yang konsisten dengan temuan narasi di bagian 6.
- Pada TF-IDF, buzzer tersebar jarang di sekitar awan normal. Pada IndoBERT dan IndoBERTweet, buzzer lebih terpisah dari massa
  normal. Ini pertanda awal bahwa embedding kontekstual lebih mudah dipisahkan model.

## grid
**Analisis perbandingan embedding × model:**
- **Di validasi silang semua tampak setara.** Rata-rata PR-AUC per embedding (5 algoritma) hanya berkisar 0,87–0,89: TF-IDF 0,885,
  Word2Vec 0,872, FastText 0,880, IndoBERT 0,887, IndoBERTweet 0,889. Validasi silang tidak bisa membedakan representasi.
- **Di data uji gold bedanya jelas.** Rata-rata PR-AUC uji: IndoBERTweet **0,927**, IndoBERT **0,926**, FastText 0,898, Word2Vec
  0,880, TF-IDF **0,844**. Hal ini berlaku untuk hampir semua algoritma, jadi tidak bergantung pada satu kombinasi yang kebetulan
  bagus. Kombinasi tertinggi: IndoBERT + MLP (0,967) dan IndoBERT + Random Forest (0,956).
- **Kenapa?** Akun uji diambil acak dari korpus, jadi banyak membawa kampanye yang **tidak ada** di data latih. TF-IDF dan
  Word2Vec bergantung pada kata atau tagar spesifik kampanye yang sudah dikenal, sehingga gagal untuk kampanye baru. IndoBERT dan
  IndoBERTweet menangkap **gaya dan nada** (pujian seragam, ajakan, bahasa promosi), yang tetap sama walaupun topiknya berbeda.
  FastText berada di tengah karena memahami bentuk kata.
- **Algoritma:** pada embedding padat, Random Forest dan MLP paling baik. SVM linear paling lemah karena C tidak di-*tuning*
  (C = 0,1 kemungkinan terlalu ketat). kNN cosine cukup baik, artinya akun dengan embedding mirip cenderung berlabel sama.
- Model teratas menurut validasi silang di grid ini (Word2Vec + Random Forest, 0,914) hanya mendapat 0,892 di uji. Sekali lagi,
  validasi silang di data latih ini kurang bisa dipercaya untuk memilih model.

## m6
**Analisis M6:** IndoBERTweet terpilih sebagai embedding Transformer terbaik menurut validasi silang (0,913 vs IndoBERT 0,908).
Digabung dengan fitur teks dan perilaku, M6 mendapat PR-AUC uji **0,961**, jauh di atas M5 (0,842) yang memakai TF-IDF dengan
fitur yang sama. Jadi kelemahan M5 di data uji berasal dari representasi teksnya, bukan dari fitur perilaku. Embedding
kontekstual menutup kelemahan itu. F1 M6 (0,820) lebih rendah dari PR-AUC-nya karena ambang dari validasi silang tidak pas untuk
data uji yang porsi buzzernya lebih kecil (29% vs 43%).

## finetune
**Analisis fine-tuning:**
- Loss turun teratur di setiap run (±0,38 → ±0,20 → ±0,13) tanpa lonjakan. Pelatihan stabil walau hanya 4 lapisan teratas yang dilatih.
- Di validasi silang hasilnya **setara** dengan model lain (PR-AUC 0,912 vs M6 0,916 dan M4 0,922). Fine-tuning tidak memberi
  lompatan di data latih.
- Di data uji gold justru **terbaik di antara model tunggal**: PR-AUC 0,968, F1 0,893, presisi 0,833, recall 0,962 (25 dari 26 buzzer
  tertangkap). Dibanding M6 (embedding beku + logistic), presisinya naik dari 0,714 ke 0,833.
- Model belajar per pesan (label akun diwariskan ke pesannya), lalu skor akun = rata-rata peluang pesannya. Jadi model ini **hanya
  membaca teks**, tanpa angka perilaku. Ini sebab ia tidak ikut "terbantu" bias penilai yang melihat angka perilaku, dan bertahan di
  data uji yang penilainya tidak melihat angka itu.
- Biaya: ±26 menit per run di GTX 1650 (6 run ≈ 2,7 jam), dibanding beberapa detik untuk model logistic.

## ensemble
**Analisis ensemble:**
- Ketiga komponen berkorelasi sedang (Spearman 0,59–0,78): M3 (kata), M6 (embedding + perilaku), dan fine-tuned (teks kontekstual)
  membuat kesalahan yang berbeda, sehingga layak digabung.
- Ensemble memberi PR-AUC **tertinggi di validasi silang (0,927)** dan **di data uji (0,971)**. Peningkatannya atas komponen terbaik kecil
  (+0,003 di uji), tetapi konsisten di dua tempat.
- F1 uji ensemble lebih rendah (0,769) karena skornya berupa peringkat relatif. Ambang yang dipilih di data latih (43% buzzer) tidak
  pindah dengan baik ke data uji (29% buzzer). Untuk dipakai sebagai daftar prioritas pemeriksaan (diurutkan), hal ini tidak
  berpengaruh. Untuk keputusan ya/tidak, ambang perlu dikalibrasi ulang.

## bootstrap
**Analisis bootstrap:**
- Selang kepercayaan model terpilih M4 **lebar** (0,697–0,932): dengan 89 akun uji, PR-AUC satu model bisa bergeser ±0,1.
- Model berbasis IndoBERT/IndoBERTweet **mengalahkan M4 pada 97–99,5% sampel ulang**. Batas bawah selang IndoBERT + MLP (0,913) dan
  M6 (0,906) bahkan di atas nilai M4 sendiri (0,833). Keunggulan embedding kontekstual **bukan kebetulan**.
- Keunggulan M3 (TF-IDF + fitur teks) atas M4 hanya terjadi pada 84% sampel ulang, dan TF-IDF saja (M2) 64%. Ini belum bisa disebut
  berbeda nyata.
- IndoBERTweet fine-tuned (0,911–1,000) dan ensemble (0,916–1,000) juga menang atas M4 pada 99,5% sampel ulang. Namun selang
  mereka **bertumpuk** dengan IndoBERT + MLP dan M6, sehingga keempat model teratas ini **tidak bisa dibedakan** dengan 89 akun uji.
- Catatan: model IndoBERT dipilih **setelah** melihat beberapa hasil uji, jadi angka 0,96–0,97 sedikit optimistis. Yang meyakinkan adalah
  **polanya**: semua model berbasis embedding IndoBERT/IndoBERTweet (beku maupun fine-tuned) di atas TF-IDF dan fitur perilaku di data uji.

## kesimpulan
## 10. Kesimpulan

1. **Dataset:** 1.115 akun (965 latih, 150 uji gold) dan 18.892 pesan media sosial Indonesia, dilabeli per akun. Kesepakatan
   penilai sedang (kappa 0,595), dan 22% akun latih `ragu`. Label buzzer sendiri tidak pasti.
2. **EDA:** buzzer tidak lebih aktif dan pesannya tidak lebih panjang. Pembedanya adalah **duplikasi** (median `duplicate_ratio` 0,40
   vs 0), **koordinasi** (thread dan menit yang sama), **profil** (akun muda, sedikit pengikut), dan **isi** (slogan dan tagar
   kampanye komersial serta pro-pemerintah).
3. **Text mining:** preprocessing bahasa Indonesia mengecilkan kosakata 56,8%. Chi-square, log-odds, NMF, dan deteksi narasi kembar
   menemukan delapan narasi kampanye dan 89 teks yang disalin ≥3 akun. Word2Vec menangkap kedekatan makna, FastText kedekatan bentuk
   kata, dan t-SNE menunjukkan buzzer membentuk banyak kelompok kampanye kecil.
4. **Perbandingan representasi (33 kandidat model):** di validasi silang semua setara (PR-AUC 0,84–0,92). Di data uji gold urutannya
   jelas: **embedding kontekstual IndoBERT/IndoBERTweet** (rata-rata 0,93; terbaik IndoBERT + MLP **0,967**, M6 **0,961**) >
   FastText (0,90) > Word2Vec (0,88) > TF-IDF (0,84) > fitur perilaku saja (M4, 0,833). Bootstrap menunjukkan keunggulan
   IndoBERT atas M4 terjadi pada ≥97% sampel ulang.
   - **Fine-tuning IndoBERTweet** (4 lapisan teratas, hanya teks) memberi model tunggal terbaik di uji: PR-AUC **0,968**, F1 **0,893**.
   - **Ensemble** M3 + M6 + fine-tuned tertinggi di validasi silang (0,927) **dan** uji (0,971), tetapi selisihnya dengan
     model IndoBERT lain masih dalam selang kepercayaan.
5. **Model terpilih dan rekomendasi:** aturan pemilihan yang ditetapkan sebelum melihat data uji (PR-AUC validasi silang tertinggi)
   memilih M4 (PR-AUC uji 0,833, ROC-AUC 0,911). Bukti dari data uji independen mendukung **pemakaian embedding IndoBERT/IndoBERTweet
   (IndoBERTweet fine-tuned, atau ensemble bila skor dipakai sebagai urutan prioritas)** untuk penerapan berikutnya, karena embedding ini menangkap gaya bahasa kampanye yang berlaku juga untuk kampanye
   baru. Rekomendasi ini perlu dikonfirmasi di data uji baru, karena dipilih setelah melihat data uji ini.
6. **Keterbatasan:**
   - Sebagian besar label latih dari satu penilai.
   - Penilai data latih melihat angka perilaku, sehingga validasi silang terlalu optimistis untuk model perilaku.
   - Data uji hanya 89 akun (selang kepercayaan lebar).
   - Hampir semua akun dari X.
   - Fine-tuning hanya 4 lapisan teratas (GPU 4 GB) dan memakan ±2,7 jam; label akun diwariskan ke semua pesannya walau tidak semua
     pesan buzzer bernada kampanye.
   - Skor model adalah **urutan prioritas untuk diperiksa manusia, bukan vonis**.
7. **Saran:** perjelas pedoman label (terutama aktivisme yang disalin), tambah penilai kedua dan sembunyikan angka perilaku saat
   menilai, *fine-tune* IndoBERTweet penuh (semua lapisan) pada data berlabel yang lebih besar, dan tambah data uji independen untuk memastikan pilihan
   model.
