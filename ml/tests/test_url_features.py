"""Offline contract and pipeline checks using inert reserved-domain fixtures."""

import contextlib
import csv
import io
import json
import math
import socket
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import requests

from ml.src import url_features as features
from ml.src.build_features import build_features
from ml.src.prepare_groups import canonical_key, domain_group, sha256_file


class FeatureContractTests(unittest.TestCase):
    def test_known_url_structure(self):
        values = features.extract_features("https://sub.example.com/a/b?x=12&y=abc#go")
        expected = {"is_https": 1, "host_label_count": 3,
                    "subdomain_label_count": 1, "registrable_domain_length": 11,
                    "suffix_length": 3, "path_length": 4, "query_length": 10,
                    "fragment_length": 2, "path_segment_count": 2,
                    "path_max_segment_length": 1, "query_parameter_count": 2,
                    "query_max_value_length": 3, "url_digit_count": 2}
        for name, value in expected.items():
            self.assertEqual(values[name], value, name)

    def test_encoding_and_original_spelling(self):
        values = features.extract_features("https://example.com/%41?q=%2F")
        self.assertEqual(values["url_encoded_byte_count"], 2)
        self.assertEqual(values["path_encoded_byte_count"], 1)
        self.assertEqual(values["query_encoded_byte_count"], 1)
        lower = features.extract_features("https://example.com/")
        upper = features.extract_features("HTTPS://EXAMPLE.COM:443/#x")
        self.assertGreater(upper["url_uppercase_ratio"], lower["url_uppercase_ratio"])
        self.assertEqual(upper["has_explicit_port"], 1)
        self.assertEqual(upper["has_nondefault_port"], 0)
        self.assertEqual(upper["fragment_length"], 1)

    def test_empty_components_and_entropy(self):
        values = features.extract_features("http://example.com")
        for name in ("path_length", "query_length", "fragment_length",
                     "path_segment_count", "query_parameter_count", "query_max_value_length"):
            self.assertEqual(values[name], 0)
        self.assertEqual(features._entropy(""), 0)
        self.assertEqual(features._entropy("aabb"), 1)
        self.assertEqual(features._entropy("abcd"), 2)

    def test_unicode_host(self):
        values = features.extract_features("https://bücher.de/")
        self.assertEqual(values["url_nonascii_count"], 1)
        self.assertEqual(values["host_has_punycode"], 1)
        self.assertEqual(values["host_length"], len("xn--bcher-kva.de"))

    def test_ip_literals(self):
        for url, is_ipv6 in (("http://192.0.2.1:8080/", 0), ("http://[2001:db8::1]/", 1)):
            with self.subTest(url=url):
                values = features.extract_features(url)
                self.assertEqual(values["host_is_ip"], 1)
                self.assertEqual(values["host_is_ipv6"], is_ipv6)
                self.assertEqual(values["registrable_domain_length"], 0)
                self.assertEqual(values["host_label_count"], 0)

    def test_invalid_or_unsupported_inputs(self):
        inputs = (None, "example.com", "file:///tmp/sample", "https://u:p@example.com/",
                  "https://bad_host.com/", "https://example.com:99999/",
                  "https://example.com/a b", "https://example.com/%GG",
                  "https://localhost/", "https://example.com/" + "a" * 2048)
        for url in inputs:
            with self.subTest(input_type=type(url).__name__):
                with self.assertRaises(ValueError):
                    features.extract_features(url)

    def test_numeric_schema_determinism_and_bounds(self):
        url = "https://example.com/" + "a" * (2048 - len("https://example.com/"))
        first = features.extract_features(url)
        self.assertEqual(first, features.extract_features(url))
        self.assertEqual(tuple(first), features.FEATURE_NAMES)
        self.assertEqual(tuple(first.values()), features.feature_vector(url))
        self.assertTrue(all(math.isfinite(value) and value >= 0 for value in first.values()))
        self.assertTrue(all(0 <= value <= 1 for key, value in first.items() if key.endswith("_ratio")))
        self.assertEqual(first["url_length"], 2048)

    def test_no_network_and_no_url_text_in_output(self):
        features._host_context.cache_clear()
        features._extractor.cache_clear()
        with patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS used")), \
                patch.object(socket.socket, "connect", side_effect=AssertionError("Network used")), \
                patch.object(requests.sessions.Session, "request", side_effect=AssertionError("HTTP used")):
            values = features.extract_features("https://example.com/path?token=PRIVATE_TEST_VALUE")
            self.assertTrue(all(isinstance(value, float) for value in values.values()))
            self.assertNotIn("PRIVATE_TEST_VALUE", json.dumps(values))
            self.assertTrue(features.schema_metadata()["psl_snapshot_sha256"])


class FeatureBuildTests(unittest.TestCase):
    URLS = ("https://example.com/", "https://sub.example.org/a?q=1", "http://192.0.2.1/a",
            "https://example.net/%41?x=abc", "https://bücher.de/", "http://[2001:db8::1]/")

    def create_source(self, root, flip_labels=False):
        split_dir = root / "data/processed/splits"
        split_dir.mkdir(parents=True)
        records = []
        for index, url in enumerate(self.URLS):
            canonical, host = canonical_key(url)
            records.append({"URL": url, "canonical_url": canonical,
                            "target": str((index + int(flip_labels)) % 2),
                            "domain_group": domain_group(host, features._extractor())})
        source = split_dir / "train.csv"
        with source.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["URL", "canonical_url", "target", "domain_group"])
            writer.writeheader()
            writer.writerows(records)
        schema = features.schema_metadata()
        counts = Counter(row["target"] for row in records)
        manifest = {
            "split_policy": "grouped-balanced-greedy-v1",
            "canonical_policy_version": schema["canonical_policy_version"],
            "grouping_dependencies": schema["dependencies"],
            "psl_snapshot_sha256": schema["psl_snapshot_sha256"],
            "partitions": {"train": {"sha256": sha256_file(source), "rows": len(records),
                "domain_groups": len({row["domain_group"] for row in records}),
                "target_counts": {"0": counts["0"], "1": counts["1"]}}},
        }
        (split_dir / "split_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return source

    def run_build(self, root):
        with contextlib.redirect_stdout(io.StringIO()) as captured:
            result = build_features(root)
        for url in self.URLS:
            self.assertNotIn(url, captured.getvalue())
        return result

    def test_csv_parity_labels_coverage_and_safe_reuse(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.create_source(root)
            original = source.read_bytes()
            manifest = self.run_build(root)
            self.assertEqual(manifest["rows"], len(self.URLS))
            self.assertTrue(all(manifest["checks_passed"].values()))
            output = root / "data/processed/features/train"
            with (output / "features.csv").open(newline="") as file:
                reader = csv.DictReader(file)
                self.assertEqual(reader.fieldnames, ["row_id", "target", *features.FEATURE_NAMES])
                records = list(reader)
            for index, row in enumerate(records):
                vector = tuple(float(row[name]) for name in features.FEATURE_NAMES)
                self.assertEqual(vector, features.feature_vector(self.URLS[index]))
                self.assertEqual(row["target"], str(index % 2))
            self.assertEqual(source.read_bytes(), original)
            before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in output.iterdir()}
            self.assertEqual(self.run_build(root), manifest)
            self.assertEqual(before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in output.iterdir()})
            (output / "features.csv").write_bytes(b"tampered\n")
            with self.assertRaises(ValueError):
                self.run_build(root)
            self.assertEqual((output / "features.csv").read_bytes(), b"tampered\n")

    def test_features_independent_of_target_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            roots = [Path(directory) / "a", Path(directory) / "b"]
            all_vectors = []
            for index, root in enumerate(roots):
                self.create_source(root, flip_labels=bool(index))
                self.run_build(root)
                with (root / "data/processed/features/train/features.csv").open(newline="") as file:
                    all_vectors.append([tuple(row[name] for name in features.FEATURE_NAMES)
                                        for row in csv.DictReader(file)])
            self.assertEqual(*all_vectors)

    def test_locked_input_checksum_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.create_source(root)
            source.write_bytes(source.read_bytes() + b"changed\n")
            with self.assertRaises(ValueError):
                self.run_build(root)
            self.assertFalse((root / "data/processed/features/train").exists())

    def test_parser_snapshot_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.create_source(root)
            path = root / "data/processed/splits/split_manifest.json"
            saved = json.loads(path.read_text())
            saved["psl_snapshot_sha256"] = "different"
            path.write_text(json.dumps(saved))
            with self.assertRaises(ValueError):
                self.run_build(root)


if __name__ == "__main__":
    unittest.main()
