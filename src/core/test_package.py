import csv,json,os,sys,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import manifests,compare,schedule

class Tests(unittest.TestCase):
 def test_locked(self):
  for split in ('test','tcs','test-erase','other'):
   with self.assertRaises(PermissionError): manifests.load_manifest(split,lock_path='anything')
 def test_real_manifests_without_pixels(self):
  with tempfile.TemporaryDirectory() as d:
   os.environ['TYPO_DATA_ROOT']=d
   self.assertEqual(len(manifests.load_manifest('train')),10000)
   self.assertEqual(len(manifests.load_manifest('val')),1000)
   with self.assertRaises(FileNotFoundError): manifests.verify_images(manifests.load_manifest('val')[:1])
 def test_val_ids(self):
  import score_helpers
  with tempfile.TemporaryDirectory() as d:
   os.environ['TYPO_DATA_ROOT']=d
   rows=manifests.load_manifest('val')
  ids=score_helpers.fixed_ids()
  self.assertEqual(ids,[r['id'] for r in rows]); self.assertEqual(len(ids),1000); self.assertEqual(len(set(ids)),1000)
  self.assertTrue(all(r['split']=='val' for r in rows))
 def test_trace_environment_does_not_import_external(self):
  from unittest.mock import patch
  import builtins,torch,score_core
  class Inputs(dict):
   def to(self,device): return self
  class Model:
   def __call__(self,**kwargs):
    class Output: pass
    result=Output(); result.logits=torch.zeros((2,1,34)); result.logits[:,0,32]=1; result.logits[:,0,33]=3
    return result
  def processor(**kwargs): return Inputs()
  original=builtins.__import__
  def guarded(name,*args,**kwargs):
   if name=='r2_trace': raise AssertionError('external trace import attempted')
   return original(name,*args,**kwargs)
  with patch.dict(os.environ,{'TYPO_R2_TRACE':'0'}), patch('builtins.__import__',side_effect=guarded), patch.object(torch.cuda,'synchronize'):
   self.assertEqual(score_core.score_batch(Model(),processor,'p',[1,2]),[(1.,3.,2.),(1.,3.,2.)])
 def test_schedule(self):
  rows=[{'label':0,'source':'s','generator':'g'} for _ in range(16)]
  a,b=schedule.make_schedule(rows,3); self.assertEqual(len(a),16); self.assertEqual(len(b),8); self.assertEqual((a,b),schedule.make_schedule(rows,3))
 def test_comparison_and_rejection(self):
  with tempfile.TemporaryDirectory() as d:
   common={'purpose':'val-diagnostic-only','ids_sha256':'i','weights_sha256':'w','manifest_sha256':'m','model_hashes_sha256':'h','torch':'t','cuda':'c','device':'d','python':'p','transformers':'t','numpy':'n','pillow':'p','tf32':False,'deterministic':False,'tail':'actual_length_no_padding','views':'clean','rows':1}
   paths=[]
   for i in range(2):
    p=Path(d)/str(i);p.mkdir(); paths.append(p)
    (p/'metadata.json').write_text(json.dumps(dict(common,batch_size=16)),encoding='utf8')
    with (p/'scores.csv').open('w',newline='',encoding='utf8') as f:
     w=csv.DictWriter(f,fieldnames=['id','view','label','logit_a','logit_b','score']);w.writeheader();w.writerow(dict(id='x',view='clean',label=0,logit_a=0,logit_b=i,score=i))
   self.assertEqual(len(compare.compare(paths)),2)
   bad=dict(common,batch_size=16,weights_sha256='other');(paths[1]/'metadata.json').write_text(json.dumps(bad),encoding='utf8')
   with self.assertRaises(ValueError): compare.compare(paths)
if __name__=='__main__':unittest.main()
