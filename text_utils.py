import re
from datetime import datetime

STOPWORDS = {
    "og", "i", "på", "av", "til", "for", "med", "som", "det", "den", "de",
    "er", "var", "ble", "har", "hadde", "fra", "om", "en", "et", "ei",
    "at", "å", "ved", "etter", "før", "under", "over", "ut", "inn", "ikke",
    "man", "hun", "han", "der", "her", "sin", "sitt", "sine",
    "pasient", "pasienten", "innlagt", "journal", "notat"
}

# epikrise_pattern = re.compile(
#     r"^\s*\bepikrise\b(?!\s+(?:t[i1l]*?|ogs[aå]|send(?:t|es)?\s+t[i1l]*?)\b|[,;A-Za-z0-9ÆØÅæøå])",
#     re.IGNORECASE,
# )

date_pattern = re.compile(
    r"(?:skrevet|diktert)\s*:?\s*([0-3OIl1][0-9OIl]\.?[0-1OIl][0-9OIl]\.?[0-9OIl]{2,4})",
    re.IGNORECASE,
)

DATE_PATTERN_GENERIC = re.compile(
    r'\b([0-3OIl1][0-9OIl]\.?[0-1OIl][0-9OIl]\.?[0-9OIl]{2,4})\b',
    re.IGNORECASE
)

WORD_PATTERN = re.compile(r"[A-Za-zÆØÅæøå0-9\-]+")

def normalize_ocr_date(date):
    replacements = {"O": "0", "o": "0", "I": "1", "l": "1"}
    for k, v in replacements.items():
        date = date.replace(k, v)
    if "." not in date and len(date) in (6, 8):
        date = f"{date[:2]}.{date[2:4]}.{date[4:]}"
    return date

def parse_normalized_date(date_str):
    if not date_str:
        return None
    parts = date_str.split(".")
    if len(parts) != 3:
        return None
    try:
        day = int(parts[0])
        month = int(parts[1])
        year = int(parts[2])
        if year < 100:
            year = 1900 + year if year >= 27 else 2000 + year
        return datetime(year, month, day).date()
    except Exception:
        return None

def clean_textline(text):
    text = re.sub(r'^[^\wÆØÅæøå]+', '', text)
    text = re.sub(r'[^\wÆØÅæøå]+$', '', text)
    return text.strip()

def extract_date(text):
    match = date_pattern.search(text)
    return normalize_ocr_date(match.group(1)) if match else None

def extract_dates(text):
    seen = set()
    dates = []
    for match in DATE_PATTERN_GENERIC.finditer(text):
        normalized = normalize_ocr_date(match.group(1))
        if normalized not in seen:
            seen.add(normalized)
            dates.append(normalized)
    return dates

def extract_terms(text):
    terms = []
    for token in WORD_PATTERN.findall(text.lower()):
        if len(token) < 3:
            continue
        if token in STOPWORDS:
            continue
        if token.isdigit():
            continue
        terms.append(token)
    return terms
