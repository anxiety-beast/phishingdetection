import unittest
from ml.src.deep_links import PAGES, audit


class DeepLinks(unittest.TestCase):
    def test_overlap_and_cutoff(self):
        result = audit([PAGES[0], PAGES[2]], {"domain:python.org"}, lambda x: [.1, .5, .8, .4])
        self.assertEqual(result["seen_in_train"]["only_deep_flagged"], 1)
        self.assertEqual(result["unseen_in_train"]["only_home_flagged"], 1)

    def test_sample(self):
        result = audit(PAGES, set(), lambda x: [0] * len(x))
        self.assertEqual(result["unseen_in_train"]["domains"], 8)
        self.assertEqual(result["unseen_in_train"]["pages"], 16)
        self.assertIsNone(result["seen_in_train"]["rate"])

    def test_invalid(self):
        for examples in [[], [PAGES[0]] * 2, ["https://example.org/"]]:
            with self.assertRaises(ValueError):
                audit(examples, set(), lambda x: [0] * len(x))
        with self.assertRaises(ValueError):
            audit(PAGES, set(), lambda x: [float("nan")] * len(x))
