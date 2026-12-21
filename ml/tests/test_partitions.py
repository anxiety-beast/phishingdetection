"""Run the complete preparation chain on reserved IPs and temporary files."""
import contextlib
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ml.src.dataset import FILENAME, fetch
from ml.src.prepare_data import prepare_data
from ml.src.prepare_groups import prepare_groups
from ml.src.prepare_splits import prepare_splits


class Partitions(unittest.TestCase):
    def test_conflicts_duplicates_and_group_isolation(self):
        with tempfile.TemporaryDirectory() as work, contextlib.redirect_stdout(io.StringIO()):
            root = Path(work)
            path = root / 'data/raw' / FILENAME
            path.parent.mkdir(parents=True)
            with path.open('w', newline='') as file:
                writer = csv.writer(file)
                writer.writerow(['URL', 'label'])
                for n in range(1, 41):
                    writer.writerow([f'https://192.0.2.{n}', '1'])
                    writer.writerow([f'https://192.0.2.{n}/sample', '0'])
                writer.writerow(['https://192.0.2.1', '1'])
                writer.writerow(['https://192.0.2.1:443/', '1'])
                writer.writerow(['https://192.0.2.42', '1'])
                writer.writerow(['https://192.0.2.42/#conflict', '0'])
            self.assertEqual(prepare_data(root)['exact_duplicate_rows_removed'], 1)
            grouped = prepare_groups(root)
            self.assertEqual(grouped['conflicting_rows_excluded'], 2)
            self.assertEqual(grouped['retained_rows'], 80)
            split = prepare_splits(root)
            self.assertEqual(len(split['pairwise_overlap']), 6)
            for audit in split['pairwise_overlap'].values():
                self.assertFalse(any(audit.values()))
            self.assertEqual(prepare_splits(root), split)
            folder = root / 'data/processed/splits'
            with (folder / 'train.csv').open() as file:
                for row in csv.DictReader(file):
                    self.assertEqual(row['target'], str(int(row['URL'].endswith('/sample'))))
            (folder / 'policy.csv').write_text('invalid')
            with self.assertRaises(ValueError):
                prepare_splits(root)

    def test_unexpected_local_dataset_is_preserved(self):
        with tempfile.TemporaryDirectory() as work, patch('ml.src.dataset.urlopen') as network:
            root = Path(work)
            path = root / 'data/raw' / FILENAME
            path.parent.mkdir(parents=True)
            path.write_text('other version')
            with self.assertRaises(ValueError):
                fetch(root)
            self.assertEqual(path.read_text(), 'other version')
            network.assert_not_called()
