"""Unit tests for vowel/consonant classification algorithms and utilities."""

import math
import os
import tempfile
import unittest

import numpy as np

import algorithm1
import classify
import evaluate
import suxotin
import utils


class TestUtils(unittest.TestCase):
    def test_parse_weighted_words_handles_word_at_count(self):
        text = "The@50468 and@31213 don't@10 zero@0 neg@-2 plainword foo@bar"
        parsed = utils.parse_weighted_words(text)
        self.assertEqual(
            parsed,
            [
                ("the", 50468),
                ("and", 31213),
                ("dont", 10),
                ("plainword", 1),
                ("foobar", 1),
            ],
        )

    def test_parse_weighted_words_preprocess_text_compat(self):
        self.assertEqual(
            utils.preprocess_text("Hello@12 world@5!"),
            ["hello", "world"],
        )

    def test_load_languages_preserves_nan_and_drops_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = os.path.join(tmp, "data")
            os.makedirs(data_dir)
            for name in ("nan", "eng", "bad"):
                with open(os.path.join(data_dir, name), "w", encoding="utf-8") as f:
                    f.write("a@1\n")

            csv_path = os.path.join(tmp, "lang_code.csv")
            with open(csv_path, "w", encoding="utf-8") as f:
                f.write("code,language\n")
                f.write("nan,Min Nan Chinese\n")
                f.write("eng,English\n")
                f.write(",Missing Code\n")
                f.write("bad,\n")

            df = utils.load_languages(test_folder=data_dir, csv_path=csv_path)
            self.assertEqual(df["code"].tolist(), ["nan", "eng"])
            self.assertEqual(
                df["language"].tolist(), ["Min Nan Chinese", "English"]
            )

    def test_load_languages_default_includes_nan_from_repo(self):
        df = utils.load_languages("Test/data")
        self.assertEqual(len(df), 503)
        self.assertIn("nan", set(df["code"]))


class TestAlgorithm1(unittest.TestCase):
    def test_zero_component_in_v1_is_not_dropped(self):
        letters = ["a", "b", "c", "d"]
        # Second singular vector (column 1) contains an exact zero for 'c'
        V = np.array(
            [
                [0.5, 0.7],
                [0.5, -0.7],
                [0.5, 0.0],
                [0.5, 0.2],
            ]
        )
        counts = np.array([100.0, 10.0, 5.0, 20.0])
        vowels, consonants = algorithm1.vowel_consonant_classification(
            V, letters, counts
        )
        self.assertEqual(set(vowels) | set(consonants), set(letters))
        self.assertEqual(set(vowels) & set(consonants), set())

    def test_weights_validation(self):
        with self.assertRaises(ValueError):
            algorithm1.algorithm1(["ab", "cd"], weights=[1.0])

    def test_gram_eigh_matches_svd_partition_on_weighted_corpus(self):
        weighted = [("ba", 100), ("be", 80), ("da", 90), ("de", 70), ("ta", 60)]
        corpus = [w for w, _ in weighted]
        weights = [c for _, c in weighted]
        vowels, consonants = algorithm1.algorithm1(corpus, weights=weights)
        self.assertEqual(set(vowels) | set(consonants), set("abdet"))
        self.assertEqual(set(vowels) & set(consonants), set())

    def test_tiebreaker_prefers_smaller_cluster(self):
        letters = ["a", "b", "c"]
        V = np.array(
            [
                [0.0, 1.0],
                [0.0, -1.0],
                [0.0, -1.0],
            ]
        )
        counts = np.array([10.0, 10.0, 10.0])
        vowels, consonants = algorithm1.vowel_consonant_classification(
            V, letters, counts
        )
        self.assertEqual(vowels, ["a"])
        self.assertEqual(consonants, ["b", "c"])


class TestSuxotin(unittest.TestCase):
    def test_frequency_matrix_uses_log1p_weights(self):
        matrix, idx = suxotin.create_frequency_matrix("ab@100")
        expected = math.log1p(100)
        self.assertAlmostEqual(matrix[idx["a"], idx["b"]], expected, places=6)
        self.assertAlmostEqual(matrix[idx["b"], idx["a"]], expected, places=6)
        self.assertEqual(matrix[idx["a"], idx["a"]], 0.0)

    def test_run_does_not_plot_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "tst")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("ba@20 da@15 be@10\n")
            orig = suxotin.visualize_classification_scores
            called = []
            suxotin.visualize_classification_scores = lambda *a, **k: called.append(True)
            try:
                output = suxotin.run("tst", "TestLang", tmp)
            finally:
                suxotin.visualize_classification_scores = orig
            self.assertEqual(called, [])
            self.assertNotIn("Visualization saved as:", output)

    def test_run_handles_non_alpha_file_without_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_path = os.path.join(tmp, "num")
            with open(data_path, "w", encoding="utf-8") as f:
                f.write("12345 !!!\n")
            output = suxotin.run("num", "Numbers", tmp, plot=True)
            self.assertIn("No alphabetic characters found", output)

    def test_classify_vowels_records_consonant_adjusted_sums(self):
        # Symmetric adjacency where 'a' is the sole vowel and 'b'/'c' stay <= 0
        matrix = np.array(
            [
                [0.0, 5.0, 5.0],
                [5.0, 0.0, 1.0],
                [5.0, 1.0, 0.0],
            ]
        )
        sums = matrix.sum(axis=1)
        idx_to_char = {0: "a", 1: "b", 2: "c"}
        vowels, consonants, adjusted = suxotin.classify_vowels(
            sums, matrix, idx_to_char
        )
        self.assertEqual(vowels, ["a"])
        self.assertEqual(consonants, ["b", "c"])
        self.assertLess(adjusted[1], 0.0)
        self.assertLess(adjusted[2], 0.0)


class TestClassify(unittest.TestCase):
    def test_max_words_applies_consistently(self):
        # First 4 lines contain only a/b/e/d; 'zzz'/'xxx'/'qqq' appear after.
        text = "ba@50\nbe@40\nda@30\nde@20\nzxz@10\nqxq@10\n"
        vowels, consonants = classify.classify(text, max_words=4)
        self.assertEqual(vowels | consonants, {"a", "b", "d", "e"})
        self.assertTrue(vowels.isdisjoint(consonants))

    def test_non_latin_and_previously_inverted_languages(self):
        if not os.path.isdir("Test/data"):
            self.skipTest("Test/data not available")

        # Bisa: previously flipped by ensemble deferring blindly to Sukhotin
        bib_v, bib_c = classify.classify(utils.get_language_data("bib", "Test/data"))
        self.assertTrue(set("aeiouɔəɛɩʋ").issubset(bib_v))
        self.assertTrue(set("aeiou").isdisjoint(bib_c))

        # Vietnamese: previously inverted because tone marks fragmented vowels
        vie_v, _ = classify.classify(utils.get_language_data("vie", "Test/data"))
        self.assertTrue(set("aeiou").issubset(vie_v))

        # Russian Cyrillic (9/10 standard vowels; rare 'э' may be missed)
        rus_v, _ = classify.classify(utils.get_language_data("rus", "Test/data"))
        self.assertGreaterEqual(len(set("аеёиоуыэюя") & rus_v), 9)
        self.assertTrue(set("аеиоуыюя").issubset(rus_v))

        # Ukrainian Cyrillic (9/10 standard vowels; rare 'є' may be missed)
        ukr_v, _ = classify.classify(utils.get_language_data("ukr", "Test/data"))
        self.assertGreaterEqual(len(set("аеєиіїоуюя") & ukr_v), 9)
        self.assertTrue(set("аеиіїоуюя").issubset(ukr_v))

        # Modern Greek
        ell_v, _ = classify.classify(utils.get_language_data("ell", "Test/data"))
        self.assertTrue(set("αεηιουω").issubset(ell_v))


class TestEvaluate(unittest.TestCase):
    def test_empty_vowel_prediction_counts_as_failure_not_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "eng"), "w", encoding="utf-8") as f:
                f.write("the@10 and@5\n")
            orig_gt = evaluate.GROUND_TRUTH
            evaluate.GROUND_TRUTH = {"eng": ("English", set("ae"))}
            try:
                res = evaluate.evaluate(
                    lambda code, name, folder: f"Vowels in {name}: ",
                    test_folder=tmp,
                    label="Empty prediction test",
                )
            finally:
                evaluate.GROUND_TRUTH = orig_gt
        self.assertEqual(res["recall"], 0.0)
        self.assertEqual(res["f1"], 0.0)


if __name__ == "__main__":
    unittest.main()
