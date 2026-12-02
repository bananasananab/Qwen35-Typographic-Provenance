import argparse
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import dev_gate
import replay
import score
import stage
import workflow


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name); self.assets=self.root/'assets'; self.assets.mkdir()
        self.w=self.root/'run'; self.w.mkdir(); (self.w/'stages').mkdir()
        self.cfg={'model':str(self.assets),'fonts':str(self.assets),'data_root':str(self.assets),'old_c_path':str(self.root/'old.pt'),'work_dir':str(self.w),'asset_roots':[str(self.assets)]}
        self.reg=self.w/'registration.json'; self.decision=self.w/'batch-decision.json'; self.fp=self.w/'fingerprint.json'
        self.reg.write_text(json.dumps({'stable_fingerprint_sha256':'a'*64,'package_sha256':'b'*64,'old_c_weights':{'path':self.cfg['old_c_path'],'sha256':workflow.OLD_HASH}}))
        self.decision.write_text('{"batch_star":16}'); self.fp.write_text('{}')
    def test_train_score_replay_gate_chain(self):
        ids, labels=dev_gate.load_labels(dev_gate.HERE/'manifest-val.jsonl',dev_gate.HERE/'val-ids.json')
        rows=[{'id':i,'label':labels[i]} for i in ids]
        smoke=self.root/'smoke'; smoke.write_text('ok')
        workflow.save(self.w/'stages'/'smoke-30.receipt.json',{'status':'ok','exit_code':0,'outputs':[workflow.ref(smoke)]})
        workflow.save(self.w/'smoke-check.json',{'status':'pass'})
        def generate(rows, views, batch, runtime, timing):
            for i,row in enumerate(rows):
                a=0.; b=float(row['label'])
                yield row,'clean',a,b,b-a,i//batch,min(batch,len(rows)-i//batch*batch),i%batch
        cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda:None,synchronize=lambda:None,max_memory_allocated=lambda:1,max_memory_reserved=lambda:2,get_device_properties=lambda _:types.SimpleNamespace(total_memory=100))
        def fake_run(args,check=False,**kwargs):
            name=Path(args[1]).name; argv=list(args[2:])
            if name=='render_entry.py': name=argv.pop(0)
            if name=='train.py':
                out=Path(argv[argv.index('--out')+1]); out.mkdir(); seed=int(argv[argv.index('--seed')+1]); (out/'weights.pt').write_text(str(seed)); (out/'train-log.jsonl').write_text('synthetic')
            elif name=='score.py':
                a=score.arguments().parse_args(argv); score.execute(a)
            elif name=='replay.py':
                a=replay.arguments().parse_args(argv); replay.execute(a)
            elif name=='dev_gate.py':
                result=dev_gate.run(argv[argv.index('--config')+1],argv[argv.index('--out')+1])
                return types.SimpleNamespace(returncode=0 if result['status']=='pass' else 1)
            else: raise AssertionError(name)
            return types.SimpleNamespace(returncode=0)
        def fake_call(name,*args):
            self.assertEqual(name,'dev_gate.py'); dev_gate.run(args[1],args[3])
        def checkpoint(path): return {'arm':'C','seed':int(Path(path).read_text()),'steps':1250}
        with patch('stage.verify_package'), patch('stage.fingerprint_check'), patch('stage.gpu_name',return_value='CPU stub'), patch('stage.subprocess.run',side_effect=fake_run), patch('workflow.call',side_effect=fake_call), patch('workflow.Workflow.check_smoke_existing'), patch('score.check_fingerprint',return_value=('a'*64,'b'*64)), patch('score.select_rows',return_value=rows), patch('score.load_runtime',return_value=None), patch('score.iter_scores',side_effect=generate), patch('dev_gate.checkpoint',side_effect=checkpoint), patch.dict('sys.modules',{'torch':types.SimpleNamespace(cuda=cuda),'render_views':types.SimpleNamespace(SMOKE=('clean',))}):
            workflow.Workflow(self.cfg).new_c(workflow.digest(self.reg),workflow.digest(self.decision))
        gate=json.loads((self.w/'development-gate.json').read_text()); self.assertEqual(gate['status'],'pass')
        self.assertEqual(set(gate['seeds']),set(map(str,workflow.SEEDS)))
    def test_diag_fixed_order_oom_and_hard_stop(self):
        w=workflow.Workflow(self.cfg); seen=[]
        def fake_stage(name,label,args,outputs,prereqs=()):
            seen.append(label); out=Path(outputs[0]); out.parent.mkdir()
            oom=label=='b32-r1'; out.write_text(json.dumps({'exit_status':'oom' if oom else 'ok','peak_reserved_bytes':1,'total_memory_bytes':100}))
            rec=self.w/(label+'.receipt'); rec.write_text('receipt'); return (1 if oom else 0),rec
        def fake_call(name,*args): self.assertEqual(name,'batch_decide.py'); workflow.save(self.decision.with_name('decision-output.json'),{})
        with patch.object(w,'stage',side_effect=fake_stage),patch('batch_compare.checked_run'),patch('batch_compare.compare',return_value={'logits_bitwise_equal':True}),patch('workflow.call',side_effect=fake_call),patch('builtins.print'):
            w.diag(workflow.digest(self.reg),None)
        self.assertEqual(seen,['b16-r1','b32-r1','b64-r1','b64-r2','b32-r2','b16-r2'])
        self.assertEqual(len(workflow.load(self.w/'batch-runs.json')),6)

    def test_replay_internal_binding_rejected(self):
        original = replay.write_json_new
        def tamper(path, value):
            value = dict(value); value['run_id'] = 'wrong-run'
            original(path, value)
        with patch.object(replay, 'write_json_new', side_effect=tamper), self.assertRaises(RuntimeError):
            self.test_train_score_replay_gate_chain()

    def test_gate_failure_propagates(self):
        original = dev_gate.calculate
        def fail(*args):
            value = original(*args); value['status'] = 'fail'; return value
        with patch.object(dev_gate, 'calculate', side_effect=fail), self.assertRaisesRegex(RuntimeError, 'Development gate failed'):
            self.test_train_score_replay_gate_chain()
        self.assertEqual(json.loads((self.w/'development-gate.json').read_text())['status'], 'fail')

    def test_b16_oom_stops_before_second_run(self):
        w=workflow.Workflow(self.cfg); seen=[]
        def failed(name,label,args,outputs,prereqs=()):
            seen.append(label); out=Path(outputs[0]); out.parent.mkdir(); out.write_text('{"exit_status":"oom"}')
            return 1,self.w/'receipt'
        with patch.object(w,'stage',side_effect=failed), self.assertRaises(RuntimeError):
            w.diag(workflow.digest(self.reg),None)
        self.assertEqual(seen,['b16-r1']); self.assertFalse((self.w/'batch-runs.json').exists())

    def test_prepare_checks_coverage_and_scans_before_commands(self):
        cfg=dict(self.cfg,work_dir=str(self.root/'new-run'))
        with patch('workflow.call') as call, self.assertRaisesRegex(ValueError,'outside scanned roots'):
            workflow.Workflow(cfg).prepare()
        call.assert_not_called()
        cfg['old_c_path']=str(self.assets/'old.pt'); cfg['work_dir']=str(self.root/'other-run'); (self.assets/'TCS').mkdir()
        with patch('workflow.call') as call, self.assertRaisesRegex(ValueError,'Held-out'):
            workflow.Workflow(cfg).prepare()
        call.assert_not_called()

if __name__=='__main__': unittest.main()
