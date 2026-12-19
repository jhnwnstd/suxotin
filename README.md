# Vowel Identification Algorithms

Unsupervised, language-agnostic classification of letters as vowels or consonants from raw text or `word@count` frequency lists. No linguistic priors — purely statistical. Tested on 503 languages.

## Algorithms

| Script | Method | F1 (40 langs) |
|---|---|---|
| `classify.py` | Ensemble of SVD + Sukhotin + accent propagation | **0.959** |
| `algorithm1.py` | SVD spectral decomposition ([Thaine & Penn 2017](https://aclanthology.org/W17-4109/)) | 0.948 |
| `suxotin.py` | Sukhotin's adjacency algorithm (1962) | 0.861 |

**`classify.py`** is the recommended entry point. It parses `word@count` weights with `log1p(count)` scaling, uses SVD (via eigendecomposition of `A.T @ A`) as the primary classifier oriented by NFKD base-grouped mean token frequency, combines with weighted Sukhotin, and propagates vowel status to accented variants.

## Results

Across all 503 languages (475 Latin, 27 Cyrillic, 1 Greek):
- **0** languages have all of `a, e, i, o, u` inverted into consonants (down from 8)
- Identifies all 5 basic vowels in **94.4%** of languages containing them (**438/464**, or **87.1%** of all 503)
- Micro F1 = **0.959** (P = 0.943, R = 0.976) on the expanded 40-language benchmark (including Cyrillic, Greek, Bisa, Vietnamese, Haitian Creole, Serbo-Croatian, and Slovak)

## Usage

```bash
pip install -r requirements.txt

python classify.py            # recommended — writes classification_output.txt
python algorithm1.py          # SVD only — writes algorithm1_output.txt
python suxotin.py             # Sukhotin only — writes suxotin_algorithm_output.txt + charts
```

Evaluate against ground truth (40 languages):

```bash
python -c "from classify import run; from evaluate import evaluate; evaluate(run)"
```

Run unit tests:

```bash
python -m unittest -v test_project.py
```

## How It Works

**SVD (`algorithm1.py`)** builds a sparse `log1p`-weighted matrix of trigram contexts (p-frames) vs. letters and computes right singular vectors via `eigh(A.T @ A)`. The second vector splits letters (`>= 0` vs. `< 0`), and clusters are oriented by mean NFKD base-grouped token frequency so tone/diacritic variants do not fragment vowel frequency.

**Sukhotin's (`suxotin.py`)** builds a `log1p`-weighted character adjacency matrix from within-word alphabetic bigrams. It iteratively selects the highest-sum character as a vowel and subtracts its adjacency contributions until no positive sums remain. Plotting is enabled via `plot=True` (`__main__` only).

**Ensemble (`classify.py`)** runs both with consistent `max_words` slicing and token-frequency counts, verifies SVD orientation with base-grouped mean token frequency, filters disagreements using frequency thresholds, and propagates vowel status to accented variants via Unicode NFKD decomposition.

## Repository Structure

```
classify.py          Combined classifier (recommended)
algorithm1.py        SVD spectral decomposition (sparse Gram eigh)
suxotin.py           Sukhotin's adjacency algorithm
evaluate.py          Evaluation harness (40 languages with ground truth)
test_project.py      Unit test suite
utils.py             Shared I/O, word@count parsing, NFKD helper
lang_code.csv        Language code → name mapping (503 languages)
Test/data/           word@count corpus per language (503 files)
visualizations/      Per-language classification score charts
Literature/          Reference papers
```

> **Corpus note:** `Test/data/slv` contains Slovak text mislabeled under the `slv` code; `evaluate.py` reflects this by evaluating `slv` against Slovak vowels.

## References

- Sukhotin, B.V. (1962). *Eksperimental'noe vydelenie klassov bukv s pomoshch'ju elektronnoj vychislitel'noj mashiny*.
- Thaine, P. & Penn, G. (2017). [Vowel and Consonant Classification through Spectral Decomposition](https://aclanthology.org/W17-4109/). Workshop on Subword and Character Level Models in NLP, pp. 82–91.

## License

GPL-3.0 — see [LICENSE](LICENSE).
