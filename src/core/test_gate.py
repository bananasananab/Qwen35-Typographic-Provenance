import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dev_gate as gate
import cross_env


class GateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ids = ['a', 'b', 'c', 'd']
        self.labels = {'a': 0, 'b': 0, 'c': 1, 'd': 1}
        self.pred = self.root / 'pred.csv'
        self.write_rows()

    def tearDown(self):
        self.tmp.cleanup()

    def write_rows(self, changes=None):
        fields = ['run_id', 'arm', 'seed', 'pipeline', 'split', 'image_id', 'label', 'view', 'logit_a', 'logit_b', 'score', 'status']
        rows = [dict(zip(fields, [gate.RUN_ID, 'C', '20261111', 'direct', 'val', i, str(self.labels[i]), 'clean', '0', str(self.labels[i]), str(self.labels[i]), 'ok'])) for i in self.ids]
        if changes:
            changes(rows)
        with self.pred.open('w', newline='', encoding='utf8') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)

    def test_valid_and_threshold(self):
        scores = gate.read_predictions(self.pred, self.ids, self.labels, 20261111)
        self.assertEqual(gate.calculate(self.ids, self.labels, scores)['status'], 'pass')
        self.assertEqual(gate.calculate(self.ids, self.labels, [1, 1, 0, 0])['status'], 'fail')

    def test_reject_invalid_records(self):
        mutations = [lambda r: r.pop(), lambda r: r.__setitem__(1, r[0].copy()),
                     lambda r: r.reverse(), lambda r: r[0].update(label='1'),
                     lambda r: r[0].update(score='nan'), lambda r: r[0].update(score='1'),
                     lambda r: r[0].update(run_id='other'), lambda r: r[0].update(pipeline='P'),
                     lambda r: r[0].update(seed='20261112')]
        for mutate in mutations:
            with self.subTest(mutate=mutate):
                self.write_rows(mutate)
                with self.assertRaises(ValueError):
                    gate.read_predictions(self.pred, self.ids, self.labels, 20261111)

    def test_ref_and_receipt_tamper(self):
        ref = {'path': str(self.pred), 'sha256': gate.digest(self.pred)}
        receipt = self.root / 'receipt.json'
        receipt.write_text(json.dumps({'status': 'ok', 'exit_code': 0, 'outputs': [ref]}))
        receipt_ref = {'path': str(receipt), 'sha256': gate.digest(receipt)}
        gate.receipt_has(receipt_ref, self.pred)
        self.pred.write_text('tampered')
        with self.assertRaises(ValueError): gate.receipt_has(receipt_ref, self.pred)
        receipt.write_text('{}')
        with self.assertRaises(ValueError): gate.receipt_has(receipt_ref, self.pred)

    def test_gate_failure_blocks_cross_env_before_inputs(self):
        g = self.root / 'gate.json'; g.write_text('{"status":"fail"}')
        cfg = self.root / 'config.json'; cfg.write_text(json.dumps({'gate': {'path': str(g), 'sha256': gate.digest(g)}}))
        with self.assertRaisesRegex(ValueError, 'passing'):
            cross_env.run(cfg, self.root / 'out.json', self.root / 'diff.csv')

    def test_metrics_strict_infinity_and_rounding(self):
        from metrics import metrics, select_threshold
        self.assertEqual(metrics([0, 1], [0., 1.], 0.)['ber'], 0.)
        self.assertEqual(select_threshold([0, 1], [1., 1.]), -math.inf)
        adjacent = math.nextafter(1., math.inf)
        self.assertEqual(select_threshold([0, 1], [1., adjacent]), 1. / 2 + adjacent / 2)

    def test_gate_boundary_inclusive(self):
        with patch('metrics.select_threshold', return_value=0.), patch('metrics.metrics', return_value={'fpr': .3, 'fnr': .1, 'ber': .2}):
            self.assertEqual(gate.calculate(self.ids, self.labels, [0., 0., 1., 1.])['status'], 'pass')
        for field in ('fpr', 'fnr', 'ber'):
            rates = {'fpr': .1, 'fnr': .1, 'ber': .1}; rates[field] = math.nextafter(.2 if field == 'ber' else .3, math.inf)
            with patch('metrics.select_threshold', return_value=0.), patch('metrics.metrics', return_value=rates):
                self.assertEqual(gate.calculate(self.ids, self.labels, [0., 0., 1., 1.])['status'], 'fail')

    def test_complete_gate_and_evidence_rejections(self):
        ids, labels = gate.load_labels(gate.HERE / 'manifest-val.jsonl', gate.HERE / 'val-ids.json')
        def put(name, data):
            p = self.root / name; p.write_text(json.dumps(data), encoding='utf8')
            return {'path': str(p), 'sha256': gate.digest(p)}
        def receipt(name, role, prereqs, *refs):
            return put(name, {'status': 'ok', 'exit_code': 0, 'stage': role, 'fingerprint': {'stable_sha256': fingerprint}, 'prerequisites': prereqs, 'outputs': list(refs)})
        fingerprint, package = 'f' * 64, 'c' * 64
        config = {'run_id': gate.RUN_ID, 'batch_size': 16, 'stable_fingerprint_sha256': fingerprint,
                  'package_sha256': package, 'registration': put('registration.json', {'stable_fingerprint_sha256': fingerprint, 'package_sha256': package}),
                  'decision': put('decision.json', {'batch_star': 16}), 'seeds': {}}
        fields = ['run_id', 'arm', 'seed', 'pipeline', 'split', 'image_id', 'label', 'view', 'logit_a', 'logit_b', 'score', 'status']
        for seed in gate.SEEDS:
            w = self.root / ('weight-' + str(seed)); w.write_text(str(seed))
            wr = {'path': str(w), 'sha256': gate.digest(w)}
            pred = self.root / ('pred-' + str(seed) + '.csv')
            with pred.open('w', newline='', encoding='utf8') as f:
                writer = csv.writer(f); writer.writerow(fields)
                for i in ids:
                    y = labels[i]; writer.writerow([gate.RUN_ID, 'C', seed, 'direct', 'val', i, y, 'clean', 0, y, y, 'ok'])
            pr = {'path': str(pred), 'sha256': gate.digest(pred)}
            tr = receipt('train-' + str(seed), 'train', [], wr)
            side = put('side-' + str(seed), {'weights_sha256': wr['sha256'], 'prediction_sha256': pr['sha256'],
                       'stable_fingerprint_sha256': fingerprint, 'package_sha256': package, 'batch_size': 16, 'batch_star': 16, 'rows': 1000,
                       'run_id':gate.RUN_ID,'seed':seed,'arm':'C','pipeline':'direct','split':'val','purpose':'formal-val',
                       'training_receipt_sha256':tr['sha256'],'registration_sha256':config['registration']['sha256'],'decision_sha256':config['decision']['sha256']})
            sr = receipt('score-' + str(seed), 'score', [tr], pr, side)
            replay = put('replay-' + str(seed), {'status': 'pass', 'seed': seed, 'batch_size': 16,
                         'weights_sha256': wr['sha256'], 'prediction_sha256': pr['sha256'], 'first_batch_rows': 16, 'tail_batch_rows': 8,
                         'run_id':gate.RUN_ID,'batch_star':16,'sidecar_sha256':side['sha256'],'training_receipt_sha256':tr['sha256'],'stable_fingerprint_sha256':fingerprint,'package_sha256':package})
            config['seeds'][str(seed)] = {'weights': wr, 'prediction': pr, 'sidecar': side, 'replay': replay,
                'train_receipt': tr, 'score_receipt': sr,
                'replay_receipt': receipt('replay-receipt-' + str(seed), 'replay', [tr,sr], replay)}
        cfg = self.root / 'config.json'; cfg.write_text(json.dumps(config))
        def fake_checkpoint(path): return {'arm': 'C', 'seed': int(Path(path).read_text()), 'steps': 1250}
        with patch.object(gate, 'checkpoint', fake_checkpoint):
            self.assertEqual(gate.run(cfg, self.root / 'gate.json')['status'], 'pass')
            with self.assertRaises(FileExistsError): gate.run(cfg, self.root / 'gate.json')
            item = config['seeds']['20261111']
            # Rewrite the entire outer hash chain so only one internal field is wrong.
            paths = {k: Path(item[k]['path']) for k in ('sidecar','replay','score_receipt','replay_receipt')}
            originals = {k: p.read_bytes() for k,p in paths.items()}
            def rewrite(p, value): p.write_text(json.dumps(value), encoding='utf8')
            side_fields = ('training_receipt_sha256','registration_sha256','decision_sha256','run_id','seed','arm','pipeline','split','purpose','batch_star','stable_fingerprint_sha256','package_sha256')
            replay_fields = ('run_id','batch_star','sidecar_sha256','training_receipt_sha256','stable_fingerprint_sha256','package_sha256')
            for kind, fields in [('sidecar',side_fields),('replay',replay_fields)]:
                for field in fields:
                    for k,p in paths.items(): p.write_bytes(originals[k])
                    copy = json.loads(json.dumps(config)); current = copy['seeds']['20261111']
                    value = json.loads(paths[kind].read_text(encoding='utf8')); value[field] = 'wrong'; rewrite(paths[kind],value)
                    current[kind]['sha256'] = gate.digest(paths[kind])
                    sr = json.loads(paths['score_receipt'].read_text(encoding='utf8'))
                    rep = json.loads(paths['replay'].read_text(encoding='utf8'))
                    if kind == 'sidecar':
                        sr['outputs'][1]['sha256'] = current['sidecar']['sha256']; rewrite(paths['score_receipt'],sr)
                        current['score_receipt']['sha256'] = gate.digest(paths['score_receipt'])
                        rep['sidecar_sha256'] = current['sidecar']['sha256']; rewrite(paths['replay'],rep)
                        current['replay']['sha256'] = gate.digest(paths['replay'])
                    rr = json.loads(paths['replay_receipt'].read_text(encoding='utf8'))
                    rr['outputs'][0]['sha256'] = current['replay']['sha256']; rr['prerequisites'][1]['sha256'] = current['score_receipt']['sha256']
                    rewrite(paths['replay_receipt'],rr); current['replay_receipt']['sha256'] = gate.digest(paths['replay_receipt'])
                    cfg.write_text(json.dumps(copy))
                    with self.subTest(kind=kind, field=field), self.assertRaises(ValueError): gate.run(cfg,self.root/'bad-internal.json')
            for k,p in paths.items(): p.write_bytes(originals[k])
            train_path=Path(item['train_receipt']['path']); train_original=train_path.read_bytes()
            for role in ('train_receipt','score_receipt','replay_receipt'):
                for field in ('stage','fingerprint','prerequisites'):
                    for k,p in paths.items(): p.write_bytes(originals[k])
                    train_path.write_bytes(train_original)
                    copy=json.loads(json.dumps(config)); current=copy['seeds']['20261111']
                    target=Path(current[role]['path']); obj=json.loads(target.read_text(encoding='utf8'))
                    obj[field] = {'stable_sha256':'wrong'} if field=='fingerprint' else ([{'path':str(self.pred),'sha256':gate.digest(self.pred)}] if field=='prerequisites' else 'wrong')
                    rewrite(target,obj); current[role]['sha256']=gate.digest(target)
                    if role=='train_receipt':
                        side=json.loads(paths['sidecar'].read_text(encoding='utf8')); side['training_receipt_sha256']=current['train_receipt']['sha256']; rewrite(paths['sidecar'],side); current['sidecar']['sha256']=gate.digest(paths['sidecar'])
                        sr=json.loads(paths['score_receipt'].read_text(encoding='utf8')); sr['prerequisites'][0]['sha256']=current['train_receipt']['sha256']; sr['outputs'][1]['sha256']=current['sidecar']['sha256']; rewrite(paths['score_receipt'],sr); current['score_receipt']['sha256']=gate.digest(paths['score_receipt'])
                    if role in ('train_receipt','score_receipt'):
                        rep=json.loads(paths['replay'].read_text(encoding='utf8')); rep['training_receipt_sha256']=current['train_receipt']['sha256']; rep['sidecar_sha256']=current['sidecar']['sha256']; rewrite(paths['replay'],rep); current['replay']['sha256']=gate.digest(paths['replay'])
                        rr=json.loads(paths['replay_receipt'].read_text(encoding='utf8')); rr['prerequisites']=[current['train_receipt'],current['score_receipt']]; rr['outputs'][0]['sha256']=current['replay']['sha256']; rewrite(paths['replay_receipt'],rr); current['replay_receipt']['sha256']=gate.digest(paths['replay_receipt'])
                    cfg.write_text(json.dumps(copy))
                    with self.subTest(receipt=role,field=field), self.assertRaises(ValueError): gate.run(cfg,self.root/'bad-receipt.json')
            for k,p in paths.items(): p.write_bytes(originals[k])
            train_path.write_bytes(train_original)
            cfg.write_text(json.dumps(config))
            replay_path = Path(item['replay']['path']); original = replay_path.read_bytes(); replay_path.unlink()
            with self.assertRaises(FileNotFoundError): gate.run(cfg, self.root / 'missing.json')
            replay_path.write_bytes(original)
            for key, value in [('batch_size', 32), ('stable_fingerprint_sha256', 'wrong'), ('package_sha256', 'wrong')]:
                altered = dict(config); altered[key] = value; cfg.write_text(json.dumps(altered))
                with self.subTest(key=key), self.assertRaises(ValueError): gate.run(cfg, self.root / (key + '.json'))
            cfg.write_text(json.dumps(config))
        with patch.object(gate, 'checkpoint', lambda p: {'arm': 'C', 'seed': 20261111, 'steps': 30}):
            with self.assertRaisesRegex(ValueError, 'weight metadata'): gate.run(cfg, self.root / 'partial.json')


if __name__ == '__main__': unittest.main()
