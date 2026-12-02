import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import stage


class StageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.root = Path(self.tmp.name)
        self.assets = self.root / 'assets'; self.assets.mkdir()
        self.out = self.root / 'result.txt'; self.receipt = self.root / 'receipt.json'
        self.spec = {'stage': 'synthetic', 'receipt': str(self.receipt), 'outputs': [str(self.out)],
                     'prerequisites': [], 'asset_roots': [str(self.assets)],
                     'fingerprint': {'model': 'synthetic', 'fonts': 'synthetic', 'baseline': 'synthetic', 'observed_output': 'synthetic', 'stable_sha256': 'x'},
                     'command': [sys.executable, '-c', 'from pathlib import Path; Path(%r).write_text("ok")' % str(self.out)]}
        self.spec_path = self.root / 'spec.json'
        self.patcher = patch.object(stage, 'fingerprint_check'); self.patcher.start(); self.addCleanup(self.patcher.stop)
        self.verifier = patch.object(stage, 'verify_package'); self.verifier.start(); self.addCleanup(self.verifier.stop)

    def tearDown(self): self.tmp.cleanup()
    def write(self): self.spec_path.write_text(json.dumps(self.spec), encoding='utf8')

    def test_success_and_output_tampering(self):
        self.write(); self.assertEqual(stage.run(self.spec_path), 0)
        stage.validate_receipt(self.receipt)
        self.out.write_text('changed')
        with self.assertRaises(ValueError): stage.validate_receipt(self.receipt)
        with self.assertRaises(FileExistsError): stage.run(self.spec_path)

    def test_failure_receipt(self):
        self.spec['command'] = [sys.executable, '-c', 'raise SystemExit(7)']; self.write()
        self.assertEqual(stage.run(self.spec_path), 7)
        self.assertEqual(json.loads(self.receipt.read_text())['status'], 'failed')
        with self.assertRaises(ValueError): stage.validate_receipt(self.receipt)

    def test_package_mismatch_stops_stage(self):
        self.write()
        with patch.object(stage,'verify_package',side_effect=ValueError('package mismatch')):
            self.assertEqual(stage.run(self.spec_path),1)
        self.assertFalse(self.out.exists())
        self.assertIn('package mismatch',json.loads(self.receipt.read_text())['error'])

    def test_heldout_rejected(self):
        (self.assets / 'TCS').mkdir(); self.write()
        self.assertEqual(stage.run(self.spec_path), 1)
        self.assertEqual(json.loads(self.receipt.read_text())['status'], 'failed')

    def test_prerequisite_receipt_hash(self):
        self.write(); stage.run(self.spec_path)
        ref = {'path': str(self.receipt), 'sha256': stage.digest(self.receipt)}
        self.spec.update(receipt=str(self.root / 'next.json'), outputs=[str(self.root / 'next.txt')], prerequisites=[ref])
        self.receipt.write_text('{}'); self.write()
        self.assertEqual(stage.run(self.spec_path), 1)


if __name__ == '__main__': unittest.main()
