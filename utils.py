import os
import unicodedata
from typing import List, Optional, Tuple

import pandas as pd

_BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def get_base_char(ch: str) -> str:
    """Strip combining diacritical marks to get the base character."""
    nfkd = unicodedata.normalize("NFKD", ch)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def get_language_data(language_code: str, test_folder: str) -> str:
    """
    Read text data for a language code from the data files.

    Returns an empty string if the file is not found or an error occurs.
    """
    filename = os.path.join(test_folder, language_code)
    if not os.path.isfile(filename):
        print(
            f"Error: File not found for language code {language_code} at {filename}"
        )
        return ""
    try:
        with open(filename, "r", encoding="utf-8") as f:
            return f.read()
    except UnicodeDecodeError:
        with open(filename, "r", encoding="latin-1") as f:
            return f.read()
    except Exception as e:
        print(f"Error reading file {filename}: {e}")
        return ""


def load_languages(
    test_folder: str = "Test/data",
    csv_path: Optional[str] = None,
) -> pd.DataFrame:
    """
    Load lang_code.csv and filter to languages that have a matching data file.

    Reads columns as strings with keep_default_na=False so valid ISO 639-3
    codes like 'nan' (Min Nan Chinese) are preserved rather than parsed as NaN.
    """
    if csv_path is None:
        csv_path = os.path.join(_BASE_DIR, "lang_code.csv")

    df = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    df.columns = df.columns.str.strip()
    df["code"] = df["code"].str.strip()
    df["language"] = df["language"].str.strip()
    df = df[(df["code"] != "") & (df["language"] != "")]

    files = {
        f
        for f in os.listdir(test_folder)
        if os.path.isfile(os.path.join(test_folder, f))
    }
    return df[df["code"].isin(files)]


def parse_weighted_words(text: str) -> List[Tuple[str, int]]:
    """
    Parse raw text or 'word@count' frequency lists into (word, count) pairs.

    Lowercases each word and retains only alphabetic characters. Tokens without
    a trailing '@<positive int>' suffix are assigned weight 1.
    """
    result: List[Tuple[str, int]] = []
    for token in text.lower().split():
        count = 1
        word = token
        if "@" in token:
            candidate, suffix = token.rsplit("@", 1)
            unsigned = suffix[1:] if suffix.startswith("-") else suffix
            if unsigned and unsigned.isascii() and unsigned.isdigit():
                parsed = int(suffix)
                if parsed <= 0:
                    continue
                word = candidate
                count = parsed
        cleaned = "".join(ch for ch in word if ch.isalpha())
        if cleaned:
            result.append((cleaned, count))
    return result


def preprocess_text(text: str) -> List[str]:
    """
    Lowercase the text and split into words, keeping only alphabetic characters.
    """
    return [word for word, _ in parse_weighted_words(text)]
