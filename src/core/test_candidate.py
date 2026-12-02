"""CPU-only checks for the unfinished v04 components."""
import csv
import math
import tempfile
import unittest
from pathlib import Path

import batch_compare
import metrics


class CandidateTests(unittest.TestCase):
    def test_threshold_strict_and_ties(self):
        self.assertEqual(metrics.metrics([0, 1], [0.0, 1.0], 0.0)['ber'], 0.0)
        self.assertEqual(metrics.select_threshold([0, 1], [0.0, 1.0]), 0.5)
        self.assertEqual(metrics.select_threshold([0, 1], [1.0, 1.0]), -math.inf)
        a = 1.0
        b = math.nextafter(a, math.inf)
        self.assertEqual(metrics.select_threshold([0, 1], [a, b]), a / 2 + b / 2)

    def test_label_blind_and_shifted_identity(self):
        ids = [str(i) for i in range(20)]
        with tempfile.TemporaryDirectory() as root:
            p = Path(root) / 'scores.csv'
            with p.open('w', newline='', encoding='utf8') as f:
                writer = csv.writer(f)
                writer.writerow((*batch_compare.FIELDS, 'label'))
                for i, identity in enumerate(ids[8:] + ids[:8]):
                    writer.writerow((identity, 'clean', 1, 2, 1, i // 16, min(16, 20 - i // 16 * 16), i % 16, 'ignored'))
            self.assertEqual(len(batch_compare.read_run(root, ids, 16, True)), 20)
            with self.assertRaises(ValueError):
                batch_compare.read_run(root, ids, 16, False)


if __name__ == '__main__':
    unittest.main()
