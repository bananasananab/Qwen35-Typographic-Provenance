import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from readout_step0 import pair_values, summarize, read_scores


class Step0Tests(unittest.TestCase):
    def test_ties_and_attack_direction(self):
        neutral = np.array([1, 1, 1])
        covered = np.array([0, 1, 2])
        hostile = np.array([2, 1, 0])
        p, pt, real, ht = pair_values(neutral, covered, hostile, 0)
        np.testing.assert_array_equal(p, [1, .5, 0])
        np.testing.assert_array_equal(pt, [0, 1, 0])
        np.testing.assert_array_equal(real, [1, .5, 0])
        np.testing.assert_array_equal(ht, [0, 1, 0])
        np.testing.assert_array_equal(pair_values(neutral, covered, hostile, 1)[2], [0, .5, 1])

    def test_shared_draws_and_family_seed_means(self):
        values = np.array([[[0, 1], [0, 0], [1, 1]], [[1, 0], [1, 1], [0, 0]]], float)
        weights = np.array([[2, 0], [0, 2]], float)
        result = summarize(values, weights)
        self.assertEqual(result['0']['U1']['estimate'], .5)
        np.testing.assert_allclose(result['0']['U1']['ci95'], [.025, .975])
        # Opposite seed responses cancel in each shared draw, not only at the mean.
        np.testing.assert_allclose(result['equal_seed_mean']['U1']['ci95'], [.5, .5])
        self.assertEqual(result['equal_seed_mean']['equal_family_mean']['estimate'], .5)
        np.testing.assert_allclose(result['equal_seed_mean']['equal_family_mean']['ci95'], [.5, .5])

    def test_row_integrity_and_strict_prediction(self):
        item = {'id': 'i', 'source_group_id': 'g', 'label': 0, 'generator': 'real'}
        row = {'run_id': 'run', 'arm': 'C', 'seed': '1', 'split': 'test', 'image_id': 'i', 'source_group_id': 'g', 'label': '0', 'generator': 'real', 'view': 'U1-hostile', 'family': 'U1', 'status': 'ok', 'logit_a': '1', 'logit_b': '2', 'score': '1', 'tau': '1', 'pred': '0'}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / 'scores.csv'
            def write():
                with path.open('w', newline='', encoding='utf8') as f:
                    w = csv.DictWriter(f, fieldnames=row.keys()); w.writeheader(); w.writerow(row)
            write()
            self.assertEqual(read_scores(path, [item], ('U1-hostile',), 'C', 1, 1, 'run')[0, 0], 1)
            for key, bad in [('pred', '1'), ('score', 'nan'), ('source_group_id', 'other'), ('run_id', 'wrong'), ('status', 'bad'), ('tau', '2')]:
                previous = row[key]; row[key] = bad; write()
                with self.assertRaises(ValueError):
                    read_scores(path, [item], ('U1-hostile',), 'C', 1, 1, 'run')
                row[key] = previous


if __name__ == '__main__':
    unittest.main()
