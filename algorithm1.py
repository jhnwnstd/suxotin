"""
Spectral Decomposition Algorithm for vowel/consonant classification.

Based on: Thaine & Penn (2017), "Vowel and Consonant Classification
through Spectral Decomposition".
"""

import math
import os
from collections import Counter
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import coo_matrix

from utils import (
    get_base_char,
    get_language_data,
    load_languages,
    parse_weighted_words,
)


def vowel_consonant_classification(
    V: np.ndarray,
    letters: List[str],
    letters_count: np.ndarray,
) -> Tuple[List[str], List[str]]:
    """
    Classify letters by the sign of the second right singular vector.

    Letters with V1[idx] >= 0 go into the positive cluster so no character is
    silently dropped at exact zero. Orients clusters by mean NFKD-base-grouped
    token frequency (higher = vowels), avoiding frequency fragmentation on
    diacritic/tone-heavy orthographies. Cluster size (smaller = vowels) breaks
    exact ties.
    """
    V1 = V[:, 1]
    cluster_pos = [
        letter for idx, letter in enumerate(letters) if V1[idx] >= 0
    ]
    cluster_neg = [
        letter for idx, letter in enumerate(letters) if V1[idx] < 0
    ]

    if not cluster_pos or not cluster_neg:
        return cluster_pos, cluster_neg

    base_counts: Counter[str] = Counter()
    for letter, count in zip(letters, letters_count):
        base_counts[get_base_char(letter)] += float(count)

    mean_pos = float(
        np.mean([base_counts[get_base_char(ch)] for ch in cluster_pos])
    )
    mean_neg = float(
        np.mean([base_counts[get_base_char(ch)] for ch in cluster_neg])
    )

    if mean_pos > mean_neg:
        return cluster_pos, cluster_neg
    if mean_neg > mean_pos:
        return cluster_neg, cluster_pos

    # Tiebreaker: smaller cluster is labeled vowels
    if len(cluster_pos) <= len(cluster_neg):
        return cluster_pos, cluster_neg
    return cluster_neg, cluster_pos


def algorithm1(
    corpus: List[str],
    max_words: Optional[int] = None,
    weights: Optional[Sequence[float]] = None,
) -> Tuple[List[str], List[str]]:
    """
    Classify letters via spectral decomposition of a letter-by-p-frame matrix.

    Builds a sparse matrix A where rows are unique p-frames (trigram contexts)
    and columns are letters, weighted by log1p(token_count) when weights are
    supplied. Computes right singular vectors via eigendecomposition of the
    small Gram matrix A.T @ A (equivalent to SVD of A, much faster/smaller).
    """
    if max_words is not None:
        corpus = corpus[:max_words]
        if weights is not None:
            weights = weights[:max_words]

    if not corpus:
        return [], []

    if weights is None:
        word_weights = [1.0] * len(corpus)
    else:
        if len(weights) != len(corpus):
            raise ValueError("weights must have the same length as corpus")
        word_weights = [float(w) for w in weights]

    letters = sorted(set("".join(corpus)))
    num_letters = len(letters)
    if num_letters < 2:
        return letters, []

    letter_to_index = {letter: idx for idx, letter in enumerate(letters)}
    letters_count = np.zeros(num_letters, dtype=float)

    p_frame_indices: dict[tuple[str, str, str], int] = {}
    agg_counts: dict[Tuple[int, int], float] = {}

    for word, weight in zip(corpus, word_weights):
        if weight <= 0:
            continue
        padded = f" {word} "
        for i in range(1, len(padded) - 1):
            p_frame = (padded[i - 1], "*", padded[i + 1])
            p_idx = p_frame_indices.get(p_frame)
            if p_idx is None:
                p_idx = len(p_frame_indices)
                p_frame_indices[p_frame] = p_idx

            letter_idx = letter_to_index.get(padded[i])
            if letter_idx is not None:
                letters_count[letter_idx] += weight
                key = (p_idx, letter_idx)
                agg_counts[key] = agg_counts.get(key, 0.0) + weight

    if not agg_counts:
        return [], []

    rows, cols, vals = zip(
        *((r, c, math.log1p(v)) for (r, c), v in agg_counts.items())
    )
    num_p_frames = len(p_frame_indices)
    A = coo_matrix(
        (vals, (rows, cols)), shape=(num_p_frames, num_letters), dtype=float
    ).tocsr()

    # Right singular vectors of A = eigenvectors of A.T @ A (descending order)
    gram = (A.T @ A).toarray()
    _, eigvecs = np.linalg.eigh(gram)
    V = eigvecs[:, ::-1]

    return vowel_consonant_classification(V, letters, letters_count)


def run(
    language_code: str,
    language_name: str,
    test_folder: str,
    max_words: Optional[int] = None,
) -> str:
    """Run the algorithm for a single language and return formatted results."""
    lines = [f"\nProcessing language: {language_name} ({language_code})"]

    text = get_language_data(language_code, test_folder)
    if not text:
        lines.append(f"Error: No text data available for {language_name}")
        return "\n".join(lines)

    weighted = parse_weighted_words(text)
    if not weighted:
        lines.append(f"No valid words found in {language_name}. Skipping.")
        return "\n".join(lines)

    corpus = [w for w, _ in weighted]
    weights = [c for _, c in weighted]
    vowels, consonants = algorithm1(corpus, max_words, weights=weights)
    if not vowels and not consonants:
        lines.append(f"No vowels or consonants identified in {language_name}.")
        return "\n".join(lines)

    lines.append(
        f"Vowels in {language_name}: {', '.join(sorted(set(vowels)))}"
    )
    lines.append(
        f"Consonants in {language_name}: {', '.join(sorted(set(consonants)))}"
    )
    return "\n".join(lines)


if __name__ == "__main__":
    test_folder = os.path.join("Test", "data")
    lang_df = load_languages(test_folder)

    output_filename = "algorithm1_output.txt"
    with open(output_filename, "w", encoding="utf-8") as f:
        for _, row in lang_df.iterrows():
            f.write(run(row["code"], row["language"], test_folder) + "\n")

    print(f"Processing complete. Results saved to {output_filename}")
