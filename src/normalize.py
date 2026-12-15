import re
import unicodedata

# Başlanğıc siyahı, sonra özünüz genişləndirin
AZ_STOPWORDS = {
    "və", "ilə", "bu", "o", "bir", "də", "da", "üçün", "ki", "kimi", "amma",
    "lakin", "hər", "çox", "daha", "nə", "necə", "hansı", "harada", "kim",
    "neçə", "ya", "yaxud", "isə", "həm", "ən", "olan", "olub", "idi", "var",
}


def az_lower(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    return s.replace("I", "ı").replace("İ", "i").lower()


def normalize(text: str) -> str:
    text = az_lower(text)
    text = re.sub(r"[’ʻ`´ʼ]", "'", text)
    text = re.sub(r"[‐‑–—−]", "-", text)
    return text


def tokenize(text: str, remove_stop: bool = False) -> list:
    tokens = re.findall(r"\w+", normalize(text))
    if remove_stop:
        tokens = [t for t in tokens if t not in AZ_STOPWORDS]
    return tokens