import unittest
from collections import Counter

import numpy as np
from ml.src.v2_data import normalize, select
from ml.src.v2_features import encode
from ml.src.v2_train import metrics, logit


class V2Tests(unittest.TestCase):
    def test_scheme_and_root(self):
        for spelling in ["example.org", "https://example.org/", "http://EXAMPLE.org/#fragment"]:
            self.assertEqual(normalize(spelling), ("https://example.org/", "domain:example.org"))
        self.assertEqual(normalize("example.org/a?q=1")[0], "https://example.org/a?q=1")
        with self.assertRaises(ValueError):
            normalize("ftp://example.org/a")

    def test_exclusions(self):
        rows = [("a", "reserved", "benign"), ("b", "other", "phishing"),
                ("b", "other", "benign"), ("c", "other", "malware"), None]
        self.assertFalse(list(select(rows, {"reserved"}, Counter())))

    def test_cap_and_partition(self):
        rows = [(str(i), "one", "benign") for i in range(111)]
        selected = list(select(rows + rows, set(), Counter()))
        self.assertEqual(len(selected), 100)
        self.assertEqual(len({row[3] for row in selected}), 1)
        self.assertEqual(selected, list(select(reversed(rows), set(), Counter())))

    def test_labels_excluded(self):
        a = encode(("https://example.org/a", 1, "one", "train"))
        b = encode(("https://example.org/a", 0, "two", "validation"))
        self.assertEqual(a[:-2], b[:-2])
        self.assertEqual(len(a[:-2]), 44)

    def test_diagnostic(self):
        self.assertTrue(np.isfinite(logit(np.array([0., 1.]))).all())
        result = metrics(np.array([0, 1, 0, 1]), np.array([.5, .4, .2, .8]))
        self.assertEqual((result["fp"], result["fn"]), (1, 1))

    def test_scheme_collision_removes_both_labels(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from ml.src.v2_train import remove_collisions

        with TemporaryDirectory() as d, patch("ml.src.v2_features.ROOT", Path(d)):
            (Path(d) / "rows.csv").write_text(
                "a,0,g,original\na,1,g,original\nb,0,g,original\nb,0,g,original\nc,0,h,train\n")
            self.assertEqual(remove_collisions(), [0, 1, 3])
