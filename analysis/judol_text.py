"""Shared text handling for the judol scripts (judol_eda.py, judol_experiments.py, judol_compare.py).

normalise(text, level)
  "raw"     unchanged
  "basic"   NFKC (opens fancy letters: 𝐆𝐀𝐉𝐀𝐇𝟏𝟑𝟖 -> GAJAH138), URL -> <url>, @mention -> @user, whitespace collapsed.
            This is what kaggle/train_judol.py and judol_server.py use.
  "deobf"   basic + undo the tricks judol adverts use to dodge filters: spaced letters (M A N T A P -> MANTAP),
            dots or dashes between letters (s.l.o.t -> slot), leetspeak inside words (g4c0r -> gacor), stretched letters
            (gacoooor -> gacoor), emoji and symbols dropped.
handcrafted(texts) -> (matrix, names)   counts and ratios that describe *how* a message is written, not which words it has.
"""

import re
import unicodedata

import numpy as np

URL = re.compile(r"https?://\S+|www\.\S+")
MENTION = re.compile(r"@[\w.]+")
SPACED = re.compile(r"\b(?:[A-Za-z0-9] ){3,}[A-Za-z0-9]\b")          # "M A N T A P 8 8"
DOTTED = re.compile(r"\b(?:[A-Za-z][.\-_*]){2,}[A-Za-z]\b")          # "s.l.o.t"
LEET_WORD = re.compile(r"\b(?=\w*[A-Za-z])(?=\w*[01345@7])[\w@]{3,}\b")
LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a"})
STRETCH = re.compile(r"([a-z])\1{2,}")
BRAND = re.compile(r"\b[a-z]{3,}\d{2,4}\b")                          # gajah138, mantap88, x500 is too short to count
PHONE = re.compile(r"(?:\+?62|\b0)8\d{7,11}\b")
EMOJI = re.compile(r"[\U0001F000-\U0001FAFF☀-➿]")
MONEY = re.compile(r"\b\d+\s?(?:rb|ribu|k|jt|juta|m|miliar)\b|\brp\.?\s?\d", re.I)

# Small hand-made lexicons. They are used for EDA and as one feature group; the models never rely on them alone.
LEXICON = {
    "promo": ["gacor", "maxwin", "slot", "depo", "deposit", "wd", "withdraw", "jp", "jackpot", "scatter", "rtp", "bonus", "link",
              "bio", "daftar", "login", "situs", "bandar", "togel", "toto", "pola", "cuan", "anti rungkad", "member baru", "x500"],
    "reject": ["haram", "dosa", "stop", "berantas", "tolak", "larang", "jangan", "bangkrut", "hancur", "rugi", "miskin", "korban",
               "tangkap", "blokir", "bahaya", "candu", "kecanduan", "utang", "hutang", "cerai", "bunuh diri", "satgas"],
    "gamble_topic": ["judi", "judol", "slot", "togel", "taruhan", "kasino", "casino", "bet"],
    "lottery": ["hk", "sgp", "sdy", "lotto", "colok", "bbfs", "2d", "3d", "4d", "angka", "keluar", "result", "live draw", "prediksi"],
}


def basic(text):
    text = unicodedata.normalize("NFKC", MENTION.sub("@user", text or ""))
    return " ".join(URL.sub(" <url> ", text).split())


def deobfuscate(text):
    text = basic(text)
    text = SPACED.sub(lambda m: m.group(0).replace(" ", ""), text)
    text = DOTTED.sub(lambda m: re.sub(r"[.\-_*]", "", m.group(0)), text)

    def unleet(match):
        word = match.group(0)
        # translate g4c0r, m4xw1n (a digit between letters) and short b10; keep gajah138, 5jt, 20rb, 4d
        if re.search(r"[A-Za-z][01345@7]+[A-Za-z]", word) or re.fullmatch(r"[A-Za-z][01345@7]{1,2}", word):
            return word.translate(LEET)
        return word

    text = LEET_WORD.sub(unleet, text)
    text = STRETCH.sub(r"\1\1", text.lower())
    text = EMOJI.sub(" ", text)
    return " ".join(text.split())


def normalise(text, level="basic"):
    if level == "raw":
        return text or ""
    if level == "basic":
        return basic(text)
    if level == "deobf":
        return deobfuscate(text)
    raise ValueError(level)


def lexicon_hits(text, words):
    low = text.lower()
    return sum(1 for w in words if re.search(rf"\b{re.escape(w)}\b", low))


HANDCRAFTED = ["len_chars", "len_words", "upper_ratio", "digit_ratio", "fancy_chars", "spaced_runs", "dotted_runs", "leet_words",
               "stretched", "emoji", "urls", "phones", "brands", "money", "exclaim", "lex_promo", "lex_reject", "lex_gamble",
               "lex_lottery"]


def handcrafted_row(raw):
    raw = raw or ""
    text = basic(raw)
    letters = [c for c in text if c.isalpha()]
    n = max(1, len(text))
    low = text.lower()
    return [
        np.log1p(len(text)), np.log1p(len(text.split())),
        sum(c.isupper() for c in letters) / max(1, len(letters)),
        sum(c.isdigit() for c in text) / n,
        sum(1 for a, b in zip(raw, unicodedata.normalize("NFKC", raw)) if a != b) if len(raw) == len(unicodedata.normalize("NFKC", raw))
        else abs(len(raw) - len(unicodedata.normalize("NFKC", raw))) + 1,
        len(SPACED.findall(text)), len(DOTTED.findall(text)),
        sum(1 for w in LEET_WORD.findall(text) if re.search(r"[A-Za-z][01345@7]+[A-Za-z]", w)),
        len(STRETCH.findall(low)), len(EMOJI.findall(raw)), raw.count("http") + raw.lower().count("www."),
        len(PHONE.findall(text)), len(BRAND.findall(low)), len(MONEY.findall(text)), text.count("!"),
        lexicon_hits(text, LEXICON["promo"]), lexicon_hits(text, LEXICON["reject"]),
        lexicon_hits(text, LEXICON["gamble_topic"]), lexicon_hits(text, LEXICON["lottery"]),
    ]


def handcrafted(texts):
    return np.array([handcrafted_row(t) for t in texts], dtype=np.float32), list(HANDCRAFTED)
