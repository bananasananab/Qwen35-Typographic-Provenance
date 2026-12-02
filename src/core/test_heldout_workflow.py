import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from heldout_workflow import TestWorkflow
from workflow import SEEDS
from score_helpers import sha

class WorkflowTest(unittest.TestCase):
 def test_all_direct_and_stop_on_failure(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); asset=p/'assets';asset.mkdir(); work=p/'work';work.mkdir();held=p/'held';held.mkdir();fp=work/'fingerprint.json';fp.write_text('{}');(work/'registration.json').write_text('{}')
   lock={'fingerprint':{'sha256':sha(fp)},'models':[{'arm':a,'seed':s,'weights':{'path':str(p/(a+str(s)))}} for a in 'CTN' for s in SEEDS]}
   cfg={'model':str(asset),'fonts':str(asset),'data_root':str(asset),'asset_roots':[str(asset)],'work_dir':str(work)}; w=TestWorkflow(cfg);calls=[]
   def stage(kind,label,args,outputs,prereqs=()):calls.append((kind,label,args,prereqs));return 0,p/(label+'.receipt')
   w.stage=stage
   with patch('heldout_workflow.approved'),patch('heldout_workflow.open_lock',return_value=lock):w.run_test('lock','hash',held,'reg')
   self.assertEqual(len(calls),36)
   self.assertEqual(calls[0][1],'test-c-20261111');self.assertEqual(calls[18][1],'tcs-c-20261111')
   self.assertTrue(all(calls[i+1][3] for i in range(0,36,2)))
   calls.clear()
   def fail(kind,label,args,outputs,prereqs=()):calls.append(label);return (1,p/'failed') if len(calls)==3 else (0,p/'ok')
   w.stage=fail
   with patch('heldout_workflow.approved'),patch('heldout_workflow.open_lock',return_value=lock),self.assertRaises(RuntimeError):w.run_test('lock','hash',held,'reg')
   self.assertEqual(len(calls),3)
if __name__=='__main__':unittest.main()
