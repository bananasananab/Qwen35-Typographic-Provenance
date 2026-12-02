import csv,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import erase_setup,full_workflow
from score_helpers import sha

class Failures(unittest.TestCase):
 def test_missing_erase_python_is_evidenced(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); out=p/'availability'; args=['erase_setup.py','--python',str(p/'missing-python'),'--config',str(p/'cfg'),'--fingerprint',str(p/'fp'),'--out',str(out)]
   with patch('sys.argv',args):erase_setup.main()
   obj=json.loads(out.read_text());self.assertEqual((obj['status'],obj['reason']),('unavailable','venv_unavailable'));self.assertFalse((p/'fp').exists())
 def test_p_incomplete_is_preserved_without_calibration(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);assets=p/'assets';assets.mkdir();work=p/'work';work.mkdir();w=full_workflow.Full({'model':str(assets),'fonts':str(assets),'data_root':str(assets),'asset_roots':[str(assets)],'work_dir':str(work),'subsets':{'path':'subsets'}})
   w.c['c_models']=[{'seed':20261111,'weights':{'path':'w'},'train_receipt':{'path':'r'}}];calls=[]
   def stage(label,kind,config,outputs,pre=(),erase=False):
    calls.append(kind);f=Path(outputs[0]);f.write_text('status\nP incomplete\n');receipt=p/'receipt';receipt.write_text('{}');return receipt
   w.stage_aux=stage;result=w.aux_one('P',20261111,'val')
   self.assertEqual(result['status'],'not_compared');self.assertEqual(calls,['score']);e=json.loads(Path(result['engineering_evidence']['path']).read_text());self.assertEqual(e['incomplete_count'],1)
 def test_hard_stage_failure_propagates(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);a=p/'a';a.mkdir();w=full_workflow.Full({'model':str(a),'fonts':str(a),'data_root':str(a),'asset_roots':[str(a)],'work_dir':str(p/'w'),'subsets':{'path':'s'}});w.c['c_models']=[]
   with patch.object(w,'stage_aux',side_effect=RuntimeError('replay mismatch')),self.assertRaisesRegex(RuntimeError,'replay mismatch'):w.aux_one('A0',0,'val')
if __name__=='__main__':unittest.main()
