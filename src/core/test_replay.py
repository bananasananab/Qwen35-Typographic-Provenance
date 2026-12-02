import argparse,csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import replay
from score_helpers import FORMAL_FIELDS,sha

class ReplayTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.p=Path(self.tmp.name)
  self.ids=[str(i) for i in range(1000)]; self.rows=[{'id':x,'label':i%2} for i,x in enumerate(self.ids)]
  for name,obj in [('receipt',{}),('registration',{'stable_fingerprint_sha256':'a'*64,'package_sha256':'b'*64}),('decision',{'batch_star':16})]: (self.p/name).write_text(json.dumps(obj))
  (self.p/'weights').write_text('weight'); self.formal=self.p/'formal'; self.formal.mkdir()
  with (self.formal/'scores.csv').open('w',newline='',encoding='utf8') as f:
   w=csv.DictWriter(f,fieldnames=FORMAL_FIELDS); w.writeheader()
   for i,r in enumerate(self.rows): w.writerow(dict(run_id='run',arm='C',seed=20261111,pipeline='direct',split='val',image_id=r['id'],label=r['label'],view='clean',logit_a=1.,logit_b=2.,score=1.,status='ok',batch_index=i//16,batch_len=min(16,1000-i//16*16),position=i%16))
  self.side={'purpose':'formal-val','run_id':'run','seed':20261111,'arm':'C','pipeline':'direct','split':'val','rows':1000,'batch_size':16,'batch_star':16,'weights_sha256':sha(self.p/'weights'),'scores_sha256':sha(self.formal/'scores.csv'),'prediction_sha256':sha(self.formal/'scores.csv'),'no_adapter':False,'stable_fingerprint_sha256':'a'*64,'package_sha256':'b'*64,'training_receipt_sha256':sha(self.p/'receipt'),'registration_sha256':sha(self.p/'registration'),'decision_sha256':sha(self.p/'decision')}
  (self.formal/'sidecar.json').write_text(json.dumps(self.side))
  self.a=argparse.Namespace(seed=20261111,batch_size=16,decision=str(self.p/'decision'),registration=str(self.p/'registration'),formal_dir=str(self.formal),run_id='run',weights=str(self.p/'weights'),train_receipt=str(self.p/'receipt'),out=self.p/'replay.json')
 def run_replay(self,changed=False):
  def gen(rows,views,batch,runtime,timing):
   for i,r in enumerate(rows): yield r,'clean',1.,3. if changed and r['id']=='999' else 2.,1.,0,len(rows),i
  with patch('replay.fixed_ids',return_value=self.ids),patch('score.validate_args'),patch('score.select_rows',return_value=self.rows),patch('score.load_runtime',return_value=None),patch('score.iter_scores',side_effect=gen): replay.execute(self.a)
 def test_success_and_tail(self):
  self.run_replay(); obj=json.loads(self.a.out.read_text()); self.assertEqual((obj['first_count'],obj['tail_count']),(16,8)); self.assertEqual(obj['status'],'pass')
 def test_tail_mismatch(self):
  with self.assertRaises(ValueError): self.run_replay(True)
  self.assertFalse(self.a.out.exists())
 def test_tampered_csv(self):
  with (self.formal/'scores.csv').open('a') as f: f.write('x')
  with self.assertRaises(ValueError): self.run_replay()
 def test_wrong_weight(self):
  (self.p/'weights').write_text('other')
  with self.assertRaises(ValueError): self.run_replay()
 def test_decision_tamper(self):
  (self.p/'decision').write_text('{"batch_star":32}')
  with self.assertRaises(ValueError): self.run_replay()
 def test_missing_receipt(self):
  (self.p/'receipt').unlink()
  with self.assertRaises(FileNotFoundError): self.run_replay()
 def test_existing_receipt(self):
  self.a.out.write_text('old')
  with self.assertRaises(FileExistsError): self.run_replay()
 def test_bitwise_signed_zero(self):
  expected=[{'image_id':'x','logit_a':'0.0','logit_b':'2.0'}]
  actual=[({'id':'x'},'clean',-0.0,2.0,2.0,0,1,0)]
  with self.assertRaises(ValueError): replay.compare_logits(expected,actual)
 def test_formal_tail_sizes(self):
  self.assertEqual([1000 % n for n in (16,32,64)],[8,8,40])
if __name__=='__main__': unittest.main()
