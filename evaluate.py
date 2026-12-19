"""Evaluation harness for vowel/consonant classification algorithms."""

from typing import Callable, Dict, Optional, Set, Tuple

from utils import get_language_data, parse_weighted_words

# Ground truth: known vowels for well-studied languages across Latin, Cyrillic,
# Greek, African ATR-vowel, and tonal Latin orthographies.
# Note: Test/data/slv contains Slovak text (a, sa, na, v, to, je, ale, ako,
# boh, som, vás, vám) mislabeled under the 'slv' code; its ground truth uses
# Slovak vowels accordingly.
GROUND_TRUTH: Dict[str, Tuple[str, Set[str]]] = {
    "eng": (
        "English",
        set("aeiouy"),
    ),  # y is semi-vowel, statistically vowel-like
    "deu": ("German", set("aeiouäöüy")),  # y is a vowel in German orthography
    "fra": ("French", set("aeiouyàâèéêëîïôùûü")),
    "spa": ("Spanish", set("aeiouáéíóúü")),
    "ita": (
        "Italian",
        set("aeiouàèéìíòù"),
    ),  # í from loanwords, vowel-behaving
    "nld": ("Dutch", set("aeiouëy")),  # y (ij) functions as vowel
    "swe": ("Swedish", set("aeiouåäöy")),  # y is a standard Swedish vowel
    "por": ("Portuguese", set("aeiouàáâãéêíóôõú")),
    "fin": ("Finnish", set("aeiouyäö")),
    "ces": ("Czech", set("aeiouáéíóúůýěy")),  # ě=/ɛ/, y is a vowel in Czech
    "hun": ("Hungarian", set("aeiouáéíóöőúüű")),
    "ron": ("Romanian", set("aeiouăâî")),
    "lat": ("Latin", set("aeiouy")),  # y is a vowel (Greek-origin)
    "ind": ("Indonesian", set("aeiou")),
    "bos": ("Bosnian", set("aeiou")),
    "hbs": ("Serbo-Croatian", set("aeiou")),
    "lit": ("Lithuanian", set("aeiouąęėįūųy")),  # y is a vowel in Lithuanian
    "est": ("Estonian", set("aeiouõäöü")),
    "som": ("Somali", set("aeiou")),
    "dan": ("Danish", set("aeiouåæøy")),  # y is a vowel in Danish
    "nor": ("Norwegian", set("aeiouåæøy")),  # y is a vowel in Norwegian
    "slv": (
        "Slovak (mislabeled slv)",
        set("aeiouyáäéíóôúý"),
    ),  # Test/data/slv is Slovak text
    "pol": ("Polish", set("aeiouąęóy")),
    "afr": ("Afrikaans", set("aeiouáêëéîïôûüíóúy")),  # accented vowels + y
    "hat": ("Haitian Creole", set("aeiouèò")),
    "smo": ("Samoan", set("aeiouāēō")),  # long vowels are standard
    "fij": ("Fijian", set("aeiou")),
    "tpi": ("Tok Pisin", set("aeiou")),
    "bis": ("Bislama", set("aeiou")),
    "cha": ("Chamorro", set("aeiouåáâéóü")),  # accented vowels present in data
    "ilo": ("Ilocano", set("aeiou")),
    "ceb": ("Cebuano", set("aeiou")),
    "tgl": ("Tagalog", set("aeiouáâ")),  # accented vowels in data
    "hil": ("Hiligaynon", set("aeiou")),
    "rus": ("Russian", set("аеёиоуыэюя")),
    "ukr": ("Ukrainian", set("аеєиіїоуюя")),
    "ady": ("Adyghe", set("аеиоуыэюя")),  # і is Cyrillic palochka (consonant)
    "ell": ("Modern Greek", set("αεηιουω")),
    "bib": ("Bisa (Burkina Faso)", set("aeiouɔəɛɩʋ")),
    "vie": (
        "Vietnamese",
        set("aeiouyàáâãèéêìíòóôõùúĩũơưạảấầậẽếềểệỏốồộớờởỡợủ"),
    ),
}

RunFn = Callable[[str, str, str], str]


def parse_vowels(result: str, language_name: str) -> Set[str]:
    """Extract the vowel set from algorithm output text."""
    for line in result.split("\n"):
        if f"Vowels in {language_name}:" in line:
            parts = line.split(": ", 1)[1]
            return set(parts.split(", ")) if parts else set()
    return set()


def evaluate(
    run_fn: RunFn,
    test_folder: str = "Test/data",
    label: str = "",
) -> Dict[str, float]:
    """Run an algorithm against ground truth and print per-language + aggregate scores."""
    total_tp = total_fp = total_fn = 0
    results = []

    for code, (name, true_vowels) in GROUND_TRUTH.items():
        # Only evaluate on characters actually present in the data
        text = get_language_data(code, test_folder)
        if not text:
            continue

        output = run_fn(code, name, test_folder)
        found = parse_vowels(output, name)
        present = set("".join(w for w, _ in parse_weighted_words(text)))
        true_vowels_present = true_vowels & present

        tp = len(found & true_vowels_present)
        fp = len(found - true_vowels_present)
        fn = len(true_vowels_present - found)
        prec = tp / (tp + fp) if (tp + fp) else 0
        rec = tp / (tp + fn) if (tp + fn) else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0

        total_tp += tp
        total_fp += fp
        total_fn += fn
        results.append(
            (
                code,
                name,
                prec,
                rec,
                f1,
                sorted(found - true_vowels_present),
                sorted(true_vowels_present - found),
            )
        )

    micro_prec = (
        total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0
    )
    micro_rec = (
        total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0
    )
    micro_f1 = (
        2 * micro_prec * micro_rec / (micro_prec + micro_rec)
        if (micro_prec + micro_rec)
        else 0
    )

    header = f"=== {label} ===" if label else "=== Results ==="
    print(f"\n{header}")
    print(
        f"{'Lang':<6} {'Name':<24} {'Prec':>6} {'Rec':>6} {'F1':>6}  FP / FN"
    )
    print("-" * 94)
    for code, name, prec, rec, f1, fp_list, fn_list in results:
        extras = f"FP:{fp_list}" if fp_list else ""
        missed = f"FN:{fn_list}" if fn_list else ""
        print(
            f"{code:<6} {name:<24} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f}  {extras}  {missed}"
        )
    print("-" * 94)
    print(
        f"{'MICRO':<6} {'':24} {micro_prec:>6.3f} {micro_rec:>6.3f} {micro_f1:>6.3f}  (TP={total_tp} FP={total_fp} FN={total_fn})"
    )

    return {"precision": micro_prec, "recall": micro_rec, "f1": micro_f1}


def audit_corpus(
    run_fn: Optional[RunFn] = None,
    test_folder: str = "Test/data",
) -> Dict[str, object]:
    """
    Audit classifications across the full corpus to flag likely inversions,
    ordinary Latin consonants labeled as vowels, and 'aeiou' coverage.
    """
    from utils import load_languages

    if run_fn is None:
        from classify import run as run_fn

    df = load_languages(test_folder)
    std_cons = set("bcdfgjklmnpqrstvwxz")
    std_cons_noh = std_cons - {"h"}

    inverted = []
    cons_langs = []
    cons_langs_noh = []
    all5 = 0
    all5_eligible = 0
    empty_preds = []

    for _, row in df.iterrows():
        code, name = row["code"], row["language"]
        output = run_fn(code, name, test_folder)
        found = parse_vowels(output, name)
        text = get_language_data(code, test_folder)
        present = (
            set("".join(w for w, _ in parse_weighted_words(text)))
            if text
            else set()
        )
        if not found:
            empty_preds.append(code)
            continue

        if set("aeiou").issubset(present):
            all5_eligible += 1
            if set("aeiou").issubset(found):
                all5 += 1
            elif set("aeiou").isdisjoint(found):
                inverted.append(code)

        if "a" in present and "e" in present:
            if found & std_cons:
                cons_langs.append(code)
            if found & std_cons_noh:
                cons_langs_noh.append(code)

    print(f"\n=== Corpus Audit ({len(df)} languages) ===")
    print(f"Empty predictions: {len(empty_preds)} {empty_preds}")
    print(f"Likely inversions (all a/e/i/o/u in consonants): {len(inverted)} {inverted}")
    print(
        f"Basic 'aeiou' all found: {all5}/{all5_eligible} "
        f"({100 * all5 / all5_eligible:.1f}% of eligible; "
        f"{100 * all5 / len(df):.1f}% of all {len(df)})"
    )
    print(
        f"Latin langs with ordinary consonant in V: "
        f"{len(cons_langs)} (excl. h: {len(cons_langs_noh)})"
    )
    return {
        "total": len(df),
        "empty": empty_preds,
        "inverted": inverted,
        "all5": all5,
        "all5_eligible": all5_eligible,
        "cons_langs": len(cons_langs),
        "cons_langs_noh": len(cons_langs_noh),
    }


if __name__ == "__main__":
    from algorithm1 import run as svd_run
    from classify import run as cls_run
    from suxotin import run as sux_run

    evaluate(cls_run, label="classify.py (Ensemble)")
    evaluate(svd_run, label="algorithm1.py (SVD)")
    evaluate(sux_run, label="suxotin.py (Sukhotin)")
    audit_corpus(cls_run)
