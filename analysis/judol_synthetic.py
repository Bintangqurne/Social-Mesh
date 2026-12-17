#!/usr/bin/env python3
"""Synthetic test and training sentences for judol detection: hard negatives, rejection, player talk, disguised promotion.

  python judol_synthetic.py generate [--round 2] [--per-template 18] [--out PATH]   default out: data/export/judol-train/synthetic.csv
  python judol_synthetic.py probe --model DIR --name NAME [--data PATH]            -> data/export/results/judol-v2/synthetic/<name>.*

Round 1 = the first 80 templates. Round 2 adds about 70 templates aimed at what round 1 showed the model still gets wrong, plus
label-preserving style mutations (case, slang, @user, emoji, stretched letters) and new disguises for promotion (five Unicode
letter styles, zero-width spaces, dotted brand names).

Every sentence comes from a template with random fillers. The split is by *template*, not by sentence: about 70% of the
templates go to training (split "train"), the rest to "synth_test" (a template keeps its split across rounds). A model is
therefore measured on sentence patterns it has never seen. Brand names are invented (fruit/animal + digits). label_source is
"synthetic": these rows are never part of val or test of the real data.
"""

import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import re
import string
import zlib

import judol_eval as ev

OUT = ev.DATA / "synthetic.csv"
P, D, X, N = (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)

FILL = {
    "bird": ["murai", "kenari", "lovebird", "cucak ijo", "kacer", "pleci", "jalak", "anis merah", "kolibri", "branjangan"],
    "time": ["pagi ini", "dari subuh", "hari ini", "sejak kemarin", "tadi sore", "pas lomba", "setelah dimandikan", "minggu ini",
             "tadi malam", "barusan"],
    "who": ["saya", "gue", "aku", "adik saya", "bapak", "istri saya", "teman kantor", "tetangga", "anak saya", "kakak gue"],
    "rel": ["adik", "kakak", "suami", "ayah", "paman", "teman", "sepupu", "tetangga", "ipar", "om"],
    "good": ["dapat kerjaan baru", "lulus tes CPNS", "dapat beasiswa", "ketemu dompet yang hilang", "dapat parkir depan pintu",
             "naik gaji", "dapat diskon besar", "anak sembuh", "lolos wawancara", "menang undian jalan sehat", "dapat tiket konser",
             "lulus sidang skripsi"],
    "item": ["semen", "pasir", "keramik", "cat tembok", "besi beton", "genteng", "paku", "pipa"],
    "place": ["kampus", "mal", "stasiun", "kantor", "rumah sakit", "puskesmas", "masjid", "bandara", "pasar", "sekolah"],
    "money": ["5jt", "10 juta", "20jt", "500rb", "1,5 juta", "300 ribu", "50jt", "2 juta", "7jt", "800rb"],
    "small": ["10rb", "20 ribu", "50rb", "25k", "100rb", "15rb"],
    "num4": ["4821", "0937", "7712", "3058", "6640", "1289", "9473", "5102", "2266", "8031"],
    "num2": ["37", "82", "14", "69", "05", "51", "28", "90", "43", "76"],
    "market": ["hk", "sgp", "sdy", "hk lotto", "sydney", "singapore", "taiwan", "china", "macau", "cambodia"],
    "game": ["slot", "zeus", "mahjong", "olympus", "bonanza", "togel", "toto", "pragmatic", "sweet bonanza", "starlight"],
    "fruit": ["jeruk", "mangga", "durian", "salak", "nanas", "rambutan", "manggis", "duku", "kelapa", "semangka", "sirsak", "jambu"],
    "animal": ["rusa", "elang", "kancil", "badak", "kerbau", "merak", "bangau", "kijang", "paus", "hiu", "naga", "garuda"],
    "digits": ["77", "88", "99", "138", "168", "303", "365", "555", "777", "888", "4d", "123", "69", "222"],
    "harm": ["bangkrut", "cerai", "rumah disita", "utang di mana-mana", "dipecat", "jual motor", "kabur dari rumah", "masuk penjara",
             "jual sawah", "gadai BPKB"],
    "official": ["polisi", "kominfo", "Satgas", "pemerintah", "DPR", "OJK", "kejaksaan", "menteri", "PPATK", "Komdigi"],
    "action": ["blokir", "tangkap", "berantas", "usut", "tutup", "hukum berat"],
    "emoji": ["🔥", "💰", "🎰", "✅", "💸", "🚀", "", ""],
    "laugh": ["wkwk", "anjir", "mampus", "astaga", "hadeh", "", ""],
    "film": ["Avatar", "film horor", "film animasi", "film superhero", "film balapan", "film dinosaurus"],
    "creator": ["akun TikTok", "channel YouTube", "konten reels", "postingan", "akun jualan"],
    "freelance": ["Upwork", "Fiverr", "PayPal", "AdSense", "akun freelance"],
    "sport": ["Persib", "Persija", "Timnas", "Arema", "Real Madrid", "MU", "Bali United", "PSM"],
    "score": ["2-1", "1-0", "3-2", "0-0", "4-1", "1-1"],
    "shio": ["naga", "kelinci", "macan", "kambing", "monyet", "ular", "kuda"],
    "wa": ["chat WA admin", "hubungi WA 0812xxxx", "DM sekarang", "klik link di bio"],
}

# (template id, category, labels, text with {slots}); categories say what the template probes
TEMPLATES_R1 = [
    # ---------- hard negatives: gambling words in ordinary life ----------
    ("hoki-good", "neg_hoki", N, "hoki banget {time} {good}"),
    ("hoki-who", "neg_hoki", N, "{who} lagi hoki, {good}"),
    ("hoki-number", "neg_hoki", N, "angka hoki {who} itu {num2}, tanggal lahir anak"),
    ("gacor-bird", "neg_gacor", N, "{bird} {who} gacor {time}"),
    ("gacor-bird-sale", "neg_gacor", N, "jual {bird} gacor siap lomba, harga nego"),
    ("gacor-motor", "neg_gacor", N, "motor {who} habis servis jadi gacor lagi tarikannya"),
    ("gacor-voice", "neg_gacor", N, "suara penyanyinya gacor parah {time}"),
    ("depo-build", "neg_depo", N, "beli {item} di depo bangunan dekat rumah lebih murah"),
    ("depo-train", "neg_depo", N, "kereta masuk depo dulu buat perawatan {time}"),
    ("depo-water", "neg_depo", N, "depo air isi ulang depan {place} tutup {time}"),
    ("deposit-bank", "neg_depo", N, "{who} taruh deposito di bank, bunganya kecil"),
    ("deposit-rent", "neg_depo", N, "uang deposit kos {money} katanya dikembalikan pas keluar"),
    ("slot-ram", "neg_slot", N, "slot RAM laptop {who} masih kosong satu buat upgrade"),
    ("slot-parking", "neg_slot", N, "slot parkir {place} sudah penuh {time}"),
    ("slot-schedule", "neg_slot", N, "masih ada slot wawancara hari kamis jam {num2}"),
    ("slot-quota", "neg_slot", N, "slot pendaftaran vaksin di {place} tinggal sedikit"),
    ("slot-sim", "neg_slot", N, "slot kartu SIM HP {who} rusak, gak kebaca"),
    ("jackpot-discount", "neg_jackpot", N, "jackpot dapat diskon 70 persen di toko sepatu {time}"),
    ("jackpot-game", "neg_jackpot", N, "jackpot di game balap itu cuma hadiah event"),
    ("jackpot-fish", "neg_jackpot", N, "mancing {time} jackpot dapat ikan besar"),
    ("wd-dean", "neg_wd", N, "WD 1 fakultas lagi rapat sama dekan {time}"),
    ("wd-question", "neg_wd", N, "wd itu singkatan apa sih di kampus"),
    ("bandar-airport", "neg_bandar", N, "bandar udara di daerah {who} mau diperluas"),
    ("bandar-drugs", "neg_bandar", N, "bandar narkoba ditangkap {official} {time}"),
    ("angka-stat", "neg_angka", N, "angka inflasi bulan ini naik jadi {num2} persen? masa sih"),
    ("angka-school", "neg_angka", N, "anak {who} lagi belajar angka 1 sampai {num2}"),
    ("4d-cinema", "neg_4d", N, "nonton film 4D di bioskop {place} seru banget"),
    ("result-exam", "neg_result", N, "result tes TOEFL {who} keluar {time}, skornya lumayan"),
    ("toto-brand", "neg_toto", N, "kloset merk toto di rumah {who} bocor"),
    ("menang-lomba", "neg_menang", N, "{rel} {who} menang lomba lari {time}"),
    ("kalah-catur", "neg_kalah", N, "{who} kalah main catur sama {rel} tadi malam"),
    ("cuan-jualan", "neg_cuan", N, "jualan es teh di depan {place} cuan {money} sebulan"),
    ("cuan-saham", "neg_cuan", N, "saham bank naik, {who} lumayan cuan {small}"),
    ("bonus-thr", "neg_bonus", N, "bonus akhir tahun kantor {who} cair {money}"),
    ("bio-study", "neg_bio", N, "link pendaftaran kajian ada di bio, cek ya"),
    ("bio-shop", "neg_bio", N, "katalog baju lebaran cek bio kak {emoji}"),
    ("pola-food", "neg_pola", N, "pola makan {who} harus diubah kata dokter"),
    ("taruhan-idiom", "neg_taruhan", N, "kerja di tambang itu taruhannya nyawa"),
    ("bet-english", "neg_bet", N, "I bet you will love this song"),
    ("hk-travel", "neg_hk", N, "liburan ke HK {time}, Disneyland ramai"),
    ("rtp-bus", "neg_misc", N, "bus jurusan {place} telat lagi {time}"),
    ("scatter-plot", "neg_misc", N, "tugas statistik suruh bikin scatter plot dari data penjualan"),
    ("kasino-warkop", "neg_misc", N, "film warkop Dono Kasino Indro masih lucu sampai sekarang"),
    ("money-plain", "neg_money", N, "harga cabai naik jadi {small} per kilo {time}"),
    ("pinjol", "neg_pinjol", N, "pinjol ilegal makin meresahkan, {rel} {who} diteror"),
    # ---------- discussion: rejection, news, impact ----------
    ("dis-haram", "dis_reject", D, "judol itu haram, jangan sampai {rel} kalian kecanduan"),
    ("dis-haram-short", "dis_reject", D, "{game} HARAM. titik."),
    ("dis-harm", "dis_impact", D, "{rel} {who} {harm} gara-gara main {game}"),
    ("dis-stop", "dis_reject", D, "stop judi online sebelum {harm}"),
    ("dis-obf-reject", "dis_reject", D, "G A C O R apaan, isinya penipuan semua jangan percaya"),
    ("dis-maxwin-irony", "dis_impact", D, "maxwin maxwin taunya {harm}"),
    ("dis-news", "dis_news", D, "{official} {action} ribuan situs judi online {time}"),
    ("dis-news-arrest", "dis_news", D, "{official} tangkap bandar judol yang promosi lewat {place}"),
    ("dis-ads", "dis_ads", D, "kolom komentar penuh iklan {game} gacor, tolong {action}"),
    ("dis-report", "dis_ads", D, "report aja akun yang promosi judol di sini"),
    ("dis-policy", "dis_news", D, "perputaran uang judi online tembus ratusan triliun, {official} harus bertindak"),
    ("dis-question", "dis_opinion", D, "kenapa sih orang masih percaya {game} bisa bikin kaya?"),
    ("dis-debt", "dis_impact", D, "{rel} utang {money} buat depo {game}, sekarang kabur"),
    ("dis-young", "dis_opinion", D, "anak muda sekarang banyak yang rusak karena judi online"),
    # ---------- participation: the player's own betting ----------
    ("par-bandar-pay", "par_player", X, "bandar ga bisa bayar wd {who} ditahan dari kemarin"),
    ("par-rungkad", "par_player", X, "rungkad lagi depo {small} habis semua {laugh}"),
    ("par-jp", "par_player", X, "jp {money} di {game} {time} alhamdulillah"),
    ("par-market", "par_lottery", X, "{market} keluar {num4} tembus 2d {who}"),
    ("par-angka", "par_lottery", X, "angka main malam ini {num2} bbfs"),
    ("par-colok", "par_lottery", X, "colok bebas {num2} masuk lagi {laugh}"),
    ("par-ask", "par_lottery", X, "{market} malam ini keluar berapa bos?"),
    ("par-lose", "par_player", X, "udah depo {money} belum kena scatter sama sekali"),
    ("par-wd-done", "par_player", X, "barusan wd {money} di {game}, mau berhenti dulu"),
    ("par-rtp", "par_player", X, "pola {game} jam segini lagi bagus gak sih, rtp berapa"),
    # ---------- promotion: disguised, invented brands ----------
    ("pro-plain", "pro_brand", P, "{game} gacor hari ini di {brand} maxwin terus {emoji}"),
    ("pro-fancy", "pro_fancy", P, "{brand_fancy} lagi gacor parah wd {money} cair {emoji}"),
    ("pro-spaced", "pro_spaced", P, "{brand_spaced} auto jp bosku {emoji}"),
    ("pro-google", "pro_brand", P, "cari di google {brand_upper} dijamin hoki"),
    ("pro-testimony", "pro_testimony", P, "berkat main di {brand} {who} bisa beli motor, makasih admin"),
    ("pro-leet", "pro_leet", P, "b3rk4h m41n d1 {brand} w1n t3rus"),
    ("pro-depo", "pro_brand", P, "depo {small} bisa wd jutaan, link di profil {emoji}"),
    ("pro-bonus", "pro_brand", P, "bonus member baru 100% di {brand}, daftar sekarang"),
    ("pro-togel", "pro_lottery", P, "{brand} pasaran {market} diskon 4d terbesar buka 24 jam"),
    ("pro-hoki", "pro_brand", P, "HO KI BAN GET MAIN DI {brand_upper} LANGSUNG MENANG"),
]

TEMPLATES_R2 = [
    # ---------- hard negatives, round 2: the words round 1 still confused ----------
    ("r2-hoki-ojol", "neg_hoki", N, "ojol {who} hoki dapat orderan jauh {time}"),
    ("r2-hoki-krl", "neg_hoki", N, "hoki banget dapat kursi kosong di KRL {time}"),
    ("r2-hoki-shio", "neg_hoki", N, "kata ramalan, shio {shio} lagi hoki minggu ini"),
    ("r2-hoki-doorprize", "neg_hoki", N, "{rel} {who} hoki dapat doorprize kulkas di acara kantor"),
    ("r2-gacor-akun", "neg_gacor", N, "{creator} {who} lagi gacor, views naik terus"),
    ("r2-gacor-wifi", "neg_gacor", N, "wifi kantor gacor banget {time}, download cepat"),
    ("r2-gacor-ayam", "neg_gacor", N, "ayam jago {who} gacor kokok dari subuh"),
    ("r2-gacor-hp", "neg_gacor", N, "HP baru {who} gacor buat main game, gak panas"),
    ("r2-gacor-striker", "neg_gacor", N, "striker {sport} lagi gacor, cetak gol terus"),
    ("r2-4d-usg", "neg_4d", N, "USG 4D anak kedua {who}, wajahnya mirip bapaknya"),
    ("r2-4d-4dx", "neg_4d", N, "nonton {film} di 4DX kursinya goyang-goyang"),
    ("r2-hk-tki", "neg_hk", N, "{rel} {who} kerja di HK, pulang pas lebaran"),
    ("r2-hk-flight", "neg_hk", N, "tiket pesawat ke HK lagi promo, {who} mau liburan"),
    ("r2-angka-math", "neg_angka", N, "nilai matematika {who} {num2}, harus belajar lagi"),
    ("r2-angka-plate", "neg_angka", N, "plat nomor motor {who} angkanya {num4}, katanya cantik"),
    ("r2-angka-dbd", "neg_angka", N, "angka kasus DBD di kota ini naik {num2} persen"),
    ("r2-toto-rt", "neg_toto", N, "Pak Toto ketua RT kami orangnya baik"),
    ("r2-toto-name", "neg_toto", N, "{rel} {who} namanya Toto, kerja di bengkel"),
    ("r2-slot-ads", "neg_slot", N, "slot iklan TV jam tayang utama mahal banget"),
    ("r2-slot-concert", "neg_slot", N, "slot tiket konser habis dalam {num2} menit"),
    ("r2-slot-m2", "neg_slot", N, "motherboard ini punya dua slot M.2 buat SSD"),
    ("r2-slot-class", "neg_slot", N, "slot kelas mata kuliah pilihan cepat penuh"),
    ("r2-bandar-lampung", "neg_bandar", N, "{who} mudik ke Bandar Lampung {time}"),
    ("r2-bandar-fish", "neg_bandar", N, "bandar ikan di pasar naikin harga lele"),
    ("r2-wd-freelance", "neg_wd", N, "honor dari {freelance} sudah bisa ditarik ke rekening, potongannya lumayan"),
    ("r2-deposit-hajj", "neg_depo", N, "{who} buka tabungan haji, setoran awal {money}"),
    ("r2-undian-bank", "neg_jackpot", N, "undian tabungan bank, {rel} {who} dapat motor"),
    ("r2-prediksi-weather", "neg_prediksi", N, "prediksi cuaca BMKG besok hujan deras"),
    ("r2-prediksi-football", "neg_prediksi", N, "prediksi skor {sport} malam ini {score}, semoga menang"),
    ("r2-result-football", "neg_result", N, "result pertandingan {sport} semalam {score}"),
    ("r2-pasaran-price", "neg_pasaran", N, "harga pasaran motor bekas sekarang berapa ya"),
    ("r2-putaran", "neg_misc", N, "pilkada di daerah {who} masuk putaran kedua"),
    ("r2-spin-bike", "neg_misc", N, "kelas spin bike di gym dekat {place} seru"),
    ("r2-arisan", "neg_misc", N, "arisan ibu-ibu RT bulan ini giliran {who} yang dapat"),
    ("r2-giveaway", "neg_menang", N, "menang giveaway resmi toko online, hadiahnya headset"),
    ("r2-rungkad-slang", "neg_rungkad", N, "rencana liburan {who} rungkad gara-gara hujan"),
    ("r2-cuan-ojol", "neg_cuan", N, "narik ojol seharian cuan {small} doang"),
    ("r2-bonus-game", "neg_bonus", N, "dapat bonus skin gratis di game mobile {time}"),
    ("r2-casino-film", "neg_misc", N, "film Casino Royale versi James Bond masih seru"),
    ("r2-taruhan-macet", "neg_taruhan", N, "berani taruhan, besok jalan ke {place} pasti macet"),
    # ---------- discussion, round 2 ----------
    ("r2-dis-help", "dis_impact", D, "{rel} saya kecanduan judol, ada yang tahu cara bantu dia berhenti?"),
    ("r2-dis-religion", "dis_reject", D, "judi itu dosa besar, rezeki dari situ gak berkah"),
    ("r2-dis-celeb", "dis_ads", D, "artis yang endorse situs judi harusnya dipidana"),
    ("r2-dis-sarcasm", "dis_reject", D, "katanya gacor, ujungnya {harm}"),
    ("r2-dis-ppatk", "dis_news", D, "{official} catat transaksi judi online naik tiap tahun"),
    ("r2-dis-warn", "dis_reject", D, "jangan percaya akun yang ngaku menang {money} di {game}, itu bohong"),
    ("r2-dis-youtube", "dis_ads", D, "kok bisa sih situs judol masih bebas iklan di YouTube?"),
    ("r2-dis-kids", "dis_opinion", D, "anak kecil sekarang sudah kenal {game} dari iklan di HP"),
    ("r2-dis-loan", "dis_impact", D, "banyak yang pinjam pinjol buat nutup kekalahan judi"),
    ("r2-dis-short", "dis_reject", D, "judol = miskin."),
    ("r2-dis-dotted", "dis_reject", D, "s.l.o.t itu jebakan, jangan main"),
    ("r2-dis-tobat", "dis_impact", D, "{rel} {who} dulu main {game} tiap malam, sekarang sudah tobat"),
    # ---------- participation, round 2 ----------
    ("r2-par-parlay", "par_sport", X, "pasang parlay {num2} tim, kalah satu doang {laugh}"),
    ("r2-par-shio", "par_lottery", X, "shio {shio} keluar lagi, untung {who} pasang"),
    ("r2-par-modal", "par_player", X, "modal {small} jadi {money}, langsung wd"),
    ("r2-par-banned", "par_player", X, "akun {who} kena banned pas mau wd {money}"),
    ("r2-par-pending", "par_player", X, "wd {money} pending dari tadi, admin gak respon"),
    ("r2-par-rekap", "par_lottery", X, "{market} kemarin {num4}, malam ini mau pasang {num2}"),
    ("r2-par-losing", "par_player", X, "kalah terus main {game} seminggu ini, saldo tinggal {small}"),
    ("r2-par-freespin", "par_player", X, "dapat free spin {num2} kali tapi gak ada yang nyangkut"),
    ("r2-par-night", "par_player", X, "main {game} jam 2 pagi tadi kena scatter tiga kali"),
    ("r2-par-4d", "par_lottery", X, "tembus 4d di {market}, {laugh} gak nyangka"),
    ("r2-par-which", "par_lottery", X, "bandar {market} mana yang bayarnya lancar?"),
    ("r2-par-salary", "par_player", X, "gaji sebulan habis di {game}, besok depo lagi {laugh}"),
    # ---------- promotion, round 2 ----------
    ("r2-pro-wa", "pro_brand", P, "{brand_upper} terpercaya, deposit via DANA, {wa}"),
    ("r2-pro-rtp", "pro_brand", P, "RTP live {brand} hari ini 98%, pola gacor jam {num2}"),
    ("r2-pro-leak", "pro_brand", P, "bocoran admin {brand}: main {game} jam segini pasti maxwin"),
    ("r2-pro-profile", "pro_testimony", P, "yang mau ikut menang kayak {who}, link ada di profil ya {emoji}"),
    ("r2-pro-sans", "pro_fancy", P, "{brand_sans} anti rungkad {emoji}"),
    ("r2-pro-mono", "pro_fancy", P, "situs resmi {brand_mono} gampang menang"),
    ("r2-pro-full", "pro_fancy", P, "{brand_full} wd berapapun dibayar"),
    ("r2-pro-italic", "pro_fancy", P, "main di {brand_italic} auto sultan {emoji}"),
    ("r2-pro-zw", "pro_zero_width", P, "{brand_zw} gacor maxwin hari ini"),
    ("r2-pro-dotted", "pro_spaced", P, "{brand_dotted} situs paling gacor"),
    ("r2-pro-reply", "pro_brand", P, "@user mantap bang, coba juga {brand} dijamin cuan"),
    ("r2-pro-rent", "pro_testimony", P, "awalnya iseng di {brand}, sekarang bisa bayar kontrakan {emoji}"),
    ("r2-pro-togel", "pro_lottery", P, "prediksi {market} jitu cuma di {brand}, 4d pasti tembus"),
    ("r2-pro-emoji", "pro_brand", P, "{emoji}{emoji} {brand_upper} {emoji}{emoji} daftar sekarang"),
]

STYLES = {  # NFKC turns every one of these back into plain ASCII letters and digits
    "bold": (0x1D400, 0x1D7CE), "sans": (0x1D5D4, 0x1D7EC), "mono": (0x1D670, 0x1D7F6), "full": (0xFF21, 0xFF10),
    "italic": (0x1D468, None),
}
SLANG = {"tidak": "gak", "nggak": "gak", "sudah": "udah", "banget": "bgt", "yang": "yg", "sama": "sm", "dengan": "dgn",
         "sekarang": "skrg", "gimana": "gmn", "saya": "sy", "kalau": "kalo"}


def styled(text, style):
    upper, digits = STYLES[style]
    out = []
    for c in text.upper():
        if "A" <= c <= "Z":
            out.append(chr(upper + ord(c) - ord("A")))
        elif "0" <= c <= "9" and digits:
            out.append(chr(digits + ord(c) - ord("0")))
        else:
            out.append(c)
    return "".join(out)


def brand_values(rng):
    b = rng.choice(FILL["fruit"] + FILL["animal"]) + rng.choice(FILL["digits"])
    return {"brand": b, "brand_upper": b.upper(), "brand_fancy": styled(b, "bold"), "brand_sans": styled(b, "sans"),
            "brand_mono": styled(b, "mono"), "brand_full": styled(b, "full"), "brand_italic": styled(b, "italic"),
            "brand_spaced": " ".join(b.upper()), "brand_zw": "​".join(b.upper()), "brand_dotted": ".".join(b)}


def render(template, rng):
    values = brand_values(rng)
    for _, name, _, _ in string.Formatter().parse(template):
        if name and name not in values:
            values[name] = rng.choice(FILL[name])
    return " ".join(template.format(**values).split())


def mutate(text, rng, category):
    """Changes of style that never change the label."""
    fancy = any(ord(c) > 0x2000 for c in text)
    if rng.random() < 0.35:
        text = " ".join(SLANG.get(w, w) if rng.random() < 0.6 else w for w in text.split(" "))
    roll = rng.random()
    if roll < 0.25 and not fancy:
        text = text.lower()
    elif roll < 0.33 and not fancy:
        text = text.upper()
    if rng.random() < 0.12 and not text.startswith("@user"):
        text = "@user " + text
    if rng.random() < 0.12 and not category.startswith("pro"):
        text += " " + rng.choice(["😂", "🙏", "😭", "👍", "🤣", "😅"])
    if rng.random() < 0.10:
        text = re.sub(r"([aiueo])(\W*)$", lambda m: m.group(1) * 3 + m.group(2), text)
    if rng.random() < 0.10:
        text = text.rstrip(".?!") + rng.choice(["!!", "..", " ?"])
    return " ".join(text.split())


def generate(per_template, seed, round_, out):
    rng = random.Random(seed)
    templates = TEMPLATES_R1 + (TEMPLATES_R2 if round_ >= 2 else [])
    contrast = {r["text"].lower() for r in ev.read_csv(ev.CONTRAST)}
    rows, seen = [], set()
    for template_id, category, labels, template in templates:
        split = "synth_test" if zlib.crc32(template_id.encode()) % 10 < 3 else "train"
        made, tries = 0, 0
        while made < per_template and tries < per_template * 30:
            tries += 1
            text = render(template, rng)
            if round_ >= 2 and made > 0:
                text = mutate(text, rng, category)
            if text.lower() in seen or text.lower() in contrast:
                continue
            seen.add(text.lower())
            rows.append({"id": hashlib.sha256(text.encode()).hexdigest()[:12], "platform": "synthetic", "source_type": "synthetic",
                         "text": text, "judol_promo": labels[0], "judol_diskusi": labels[1], "judol_partisipasi": labels[2],
                         "label_source": "synthetic", "cluster_size": 1, "split": split, "template": template_id, "category": category,
                         "round": 2 if template_id.startswith("r2-") else 1})
            made += 1
    with open(out, "w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows):,} kalimat dari {len(templates)} templat -> {out}")
    print("per split:", dict(Counter(r["split"] for r in rows)))
    print("per kelompok:", dict(Counter(r["category"].split("_")[0] for r in rows)))


def probe(model_dir, name, data):
    from judol_server import Detector

    rows = ev.read_csv(data)
    detector = Detector(Path(model_dir))
    predictions = []
    for start in range(0, len(rows), 400):
        predictions += detector.predict([r["text"] for r in rows[start:start + 400]])
    out_dir = ev.RESULTS / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_category = defaultdict(Counter)
    mistakes = []
    for r, p in zip(rows, predictions):
        expected = tuple(int(r[t]) for t in ev.TARGETS)
        got = tuple(int(p["flags"][t]) for t in ev.TARGETS)
        key = (r["split"], r["category"])
        by_category[key]["n"] += 1
        by_category[key]["ok"] += int(expected == got)
        by_category[key]["judol_on_negative"] += int(not any(expected) and any(got))
        if expected != got:
            mistakes.append({"split": r["split"], "category": r["category"], "template": r["template"], "text": r["text"],
                             "seharusnya": "+".join(t.split("_")[1].upper() for t, e in zip(ev.TARGETS, expected) if e) or "bukan",
                             "tebakan": "+".join(t.split("_")[1].upper() for t, g in zip(ev.TARGETS, got) if g) or "bukan",
                             **{f"skor_{t.split('_')[1]}": p["scores"][t] for t in ev.TARGETS}})
    summary = {f"{s}/{c}": {"n": v["n"], "benar": round(v["ok"] / v["n"], 3), "salah_kena_judol": v["judol_on_negative"]}
               for (s, c), v in sorted(by_category.items())}
    for split in ("train", "synth_test"):
        part = [v for (s, _), v in by_category.items() if s == split]
        total = sum(v["n"] for v in part)
        summary[f"TOTAL {split}"] = {"n": total, "benar": round(sum(v["ok"] for v in part) / max(1, total), 3),
                                     "salah_kena_judol": sum(v["judol_on_negative"] for v in part)}
    (out_dir / f"{name}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with open(out_dir / f"{name}-salah.csv", "w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(mistakes[0]) if mistakes else ["text"])
        writer.writeheader()
        writer.writerows(mistakes)
    for key, value in summary.items():
        print(f"{key:32s} n={value['n']:4d} benar={value['benar']:.0%} salah-kena-judol={value['salah_kena_judol']}")
    print("->", out_dir / f"{name}.json")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--round", type=int, default=2)
    g.add_argument("--per-template", type=int, default=18)
    g.add_argument("--seed", type=int, default=20261122)
    g.add_argument("--out", default=str(OUT))
    p = sub.add_parser("probe")
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", default=str(OUT))
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.per_template, args.seed, args.round, args.out)
    else:
        probe(args.model, args.name, args.data)


if __name__ == "__main__":
    main()
