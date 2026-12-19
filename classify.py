"""
Combined vowel/consonant classifier — the ideal algorithm.

Ensembles two complementary approaches:
  1. SVD spectral decomposition (high precision, log1p-weighted p-frames)
  2. Sukhotin's adjacency algorithm (high recall, log1p-weighted alpha bigrams)
  3. Unicode accent propagation (catches diacritical vowel variants)
"""

import os
from collections import Counter
from typing import Optional, Set, Tuple

from algorithm1 import algorithm1
from suxotin import classify_vowels, create_frequency_matrix_from_weighted
from utils import (
    get_base_char,
    get_language_data,
    load_languages,
    parse_weighted_words,
)


def classify(
    text: str,
    max_words: Optional[int] = None,
) -> Tuple[Set[str], Set[str]]:
    """
    Classify letters in text (or 'word@count' frequency lists) as vowels
    or consonants.

    Strategy:
      - Parse word/count pairs once and apply max_words consistently to SVD,
        Sukhotin, and token-frequency statistics.
      - Orient SVD clusters using mean NFKD-base-grouped token frequency
        (rather than blindly trusting Sukhotin when they disagree).
      - Accept letters agreed on by both algorithms.
      - Accept SVD-only vowels if sufficiently frequent (>0.1% of tokens).
      - Accept Sukhotin-only vowels if at least as frequent as the most
        frequent agreed-upon vowel.
      - Propagate vowel status to accented variants via Unicode NFKD
        decomposition.

    Returns (vowels, consonants) as sets.
    """
    weighted = parse_weighted_words(text)
    if max_words is not None:
        weighted = weighted[:max_words]
    if not weighted:
        return set(), set()

    corpus = [word for word, _ in weighted]
    weights = [count for _, count in weighted]

    # --- Token frequency counts (NFKD base-grouped for orientation) ---
    freq: Counter[str] = Counter()
    base_freq: Counter[str] = Counter()
    for word, count in weighted:
        for ch in word:
            freq[ch] += count
            base_freq[get_base_char(ch)] += count
    total = sum(freq.values())

    # --- SVD classification ---
    svd_vowels, svd_consonants = algorithm1(corpus, weights=weights)
    svd_v = set(svd_vowels)
    all_chars = svd_v | set(svd_consonants)
    svd_c = all_chars - svd_v

    # --- Sukhotin classification (log1p-weighted alpha-only bigrams) ---
    matrix, char_to_index = create_frequency_matrix_from_weighted(weighted)
    sums = matrix.sum(axis=1)
    index_to_char = {idx: ch for ch, idx in char_to_index.items()}
    sux_vowels_list, _, _ = classify_vowels(sums, matrix, index_to_char)
    sux_v = {v for v in sux_vowels_list if v.strip()}

    # --- Verify SVD cluster orientation via base-grouped token frequency ---
    # Using NFKD base forms prevents tonal/diacritic variants (e.g. Vietnamese)
    # from fragmenting vowel frequency, and avoids blindly adopting a flipped
    # Sukhotin orientation (e.g. unweighted Bisa).
    if svd_v and svd_c:
        mean_v = sum(base_freq[get_base_char(ch)] for ch in svd_v) / len(svd_v)
        mean_c = sum(base_freq[get_base_char(ch)] for ch in svd_c) / len(svd_c)
        if mean_c > mean_v:
            svd_v, svd_c = svd_c, svd_v

    # --- Ensemble: SVD primary, Suxotin confirms ---
    core_vowels = svd_v & sux_v

    # Accept SVD-only vowels if they appear frequently enough (by token count)
    for ch in svd_v - sux_v:
        if total > 0 and freq.get(ch, 0) / total > 0.001:
            core_vowels.add(ch)

    # Accept Suxotin-only vowels if they are at least as frequent as the
    # most frequent agreed-upon vowel.
    if core_vowels:
        max_vowel_freq = max(freq.get(ch, 0) for ch in core_vowels)
        for ch in sux_v - svd_v:
            if freq.get(ch, 0) >= max_vowel_freq:
                core_vowels.add(ch)

    # --- Accent propagation ---
    for ch in all_chars:
        base = get_base_char(ch)
        if base != ch and base in core_vowels:
            core_vowels.add(ch)

    vowels = core_vowels & all_chars
    consonants = all_chars - vowels
    return vowels, consonants


def run(
    language_code: str,
    language_name: str,
    test_folder: str,
    max_words: Optional[int] = None,
) -> str:
    """Run the combined classifier for a single language."""
    lines = [f"\nProcessing language: {language_name} ({language_code})"]

    text = get_language_data(language_code, test_folder)
    if not text:
        lines.append(f"Error: No text data available for {language_name}")
        return "\n".join(lines)

    vowels, consonants = classify(text, max_words)
    if not vowels and not consonants:
        lines.append(f"No vowels or consonants identified in {language_name}.")
        return "\n".join(lines)

    lines.append(f"Vowels in {language_name}: {', '.join(sorted(vowels))}")
    lines.append(
        f"Consonants in {language_name}: {', '.join(sorted(consonants))}"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    test_folder = os.path.join("Test", "data")
    lang_df = load_languages(test_folder)

    output_filename = "classification_output.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        for _, row in lang_df.iterrows():
            f.write(run(row["code"], row["language"], test_folder) + "\n")

    print(f"Processing complete. Results saved to {output_filename}")
