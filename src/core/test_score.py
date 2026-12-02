import argparse, json, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch
import score
from score_helpers import check_weight, check_formal_config, check_fingerprint, sha

class ScoreTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.p=Path(self.tmp.name)
  self.weights=self.p/'weights'; self.weights.write_bytes(b'weight')
  self.receipt={'stage':'train','status':'ok','exit_code':0,'outputs':[{'path':str(self.weights),'sha256':sha(self.weights)}]}
  self.saved={'arm':'C','seed':20261111,'steps':1250,'state':{}}
 def test_binding(self): check_weight(self.saved,20261111,sha(self.weights),self.receipt,self.weights)
 def test_partial_and_wrong_seed(self):
  for update in ({'steps':30},{'seed':20261112},{'arm':'T'},{'step':1250}):
   with self.subTest(update=update), self.assertRaises(ValueError): check_weight({**self.saved,**update},20261111,sha(self.weights),self.receipt,self.weights)
 def test_receipt_rejections(self):
  for update in ({'exit_code':1},{'outputs':[{'path':str(self.weights),'sha256':'0'*64}]},{'status':'failed'},{'outputs':[]},{'stage':'score'}):
   with self.subTest(update=update), self.assertRaises(ValueError): check_weight(self.saved,20261111,sha(self.weights),{**self.receipt,**update},self.weights)
 def test_formal_configuration(self):
  reg={'stable_fingerprint_sha256':'a'*64,'package_sha256':'b'*64}
  check_formal_config(20261111,16,{'batch_star':16},reg)
  for seed,b,d,r in [(0,16,{'batch_star':16},reg),(20261111,32,{'batch_star':16},reg),(20261111,16,{'batch_star':16},{})]:
   with self.assertRaises(ValueError): check_formal_config(seed,b,d,r)
 def args(self):
  for name,obj in [('receipt',self.receipt),('registration',{'stable_fingerprint_sha256':'a'*64,'package_sha256':'b'*64}),('decision',{'batch_star':16})]: (self.p/name).write_text(json.dumps(obj))
  return argparse.Namespace(model='model',data_root='data',fonts='fonts',weights=str(self.weights),no_adapter=False,old_weights=None,ids=None,batch_size=16,views='clean',out=self.p/'out',formal_val=True,seed=20261111,train_receipt=str(self.p/'receipt'),registration=str(self.p/'registration'),decision=str(self.p/'decision'),run_id='typo-defense-c-v01',fingerprint='fp')
 def test_formal_rejects_subset_views_and_no_adapter(self):
  for key,value in [('ids','subset'),('views','smoke'),('no_adapter',True)]:
   a=self.args(); setattr(a,key,value)
   with patch('score.check_fingerprint'), self.assertRaises(ValueError): score.validate_args(a)
 def test_no_adapter_requires_unavailable_old_weights(self):
  a=self.args(); a.formal_val=False; a.no_adapter=True; a.weights=None; a.old_weights=str(self.p/'missing'); (self.p/'registration').write_text(json.dumps({'old_c_weights':{'path':a.old_weights,'sha256':'0cb7f1dc2dede4f50497bf92c13204ce1504db514d0c746ae19ad2c936f7c1e9'}}))
  with patch('score.check_fingerprint'):
   score.validate_args(a); a.old_weights=str(self.weights)
   with self.assertRaises(ValueError): score.validate_args(a)
 def test_formal_output_with_stub(self):
  a=self.args(); rows=[{'id':str(i),'label':i%2} for i in range(1000)]
  def generate(rows,views,batch,runtime,timing):
   for i,row in enumerate(rows): yield row,'clean',1.,2.,1.,i//batch,min(batch,len(rows)-i//batch*batch),i%batch
  cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda:None,synchronize=lambda:None,max_memory_allocated=lambda:1,max_memory_reserved=lambda:2,get_device_properties=lambda _:types.SimpleNamespace(total_memory=100))
  with patch('score.check_fingerprint',return_value=('a'*64,'b'*64)),patch('score.select_rows',return_value=rows),patch('score.load_runtime',return_value=None),patch('score.iter_scores',side_effect=generate),patch.dict('sys.modules',{'torch':types.SimpleNamespace(cuda=cuda),'render_views':types.SimpleNamespace(SMOKE=('clean',))}): score.execute(a)
  import csv
  with (a.out/'scores.csv').open(newline='',encoding='utf8') as f: records=list(csv.DictReader(f))
  self.assertEqual(len(records),1000); self.assertEqual(records[-1]['batch_len'],'8'); self.assertEqual(records[-1]['position'],'7')
  side=json.loads((a.out/'sidecar.json').read_text()); self.assertEqual(side['scores_sha256'],sha(a.out/'scores.csv')); self.assertEqual(side['weights_sha256'],sha(self.weights))
 def test_fingerprint_hash_and_registration(self):
  from fingerprint import stable_hash
  from score_helpers import HERE
  stable={'package_manifest_sha256':sha(HERE/'package-manifest.json'),'x':1}
  fp={'stable':stable,'stable_sha256':stable_hash(stable),'observed':{'time':'ignored'}}
  f=self.p/'fp'; f.write_text(json.dumps(fp))
  reg={'stable_fingerprint_sha256':fp['stable_sha256'],'package_sha256':stable['package_manifest_sha256']}
  check_fingerprint(f,reg)
  fp['observed']['time']='different'; f.write_text(json.dumps(fp)); check_fingerprint(f,reg)
  fp['stable']['x']=2; f.write_text(json.dumps(fp))
  with self.assertRaises(ValueError): check_fingerprint(f,reg)
 def test_adapter_metadata_rejected_before_model_loading(self):
  a=self.args(); fake_torch=types.SimpleNamespace(load=lambda *x,**k:{**self.saved,'steps':30})
  model=types.SimpleNamespace(load_detector=lambda _:self.fail('model loaded'),attach_lora=lambda _:None)
  with patch.dict('sys.modules',{'torch':fake_torch,'model':model,'render_views':types.SimpleNamespace(configure_fonts=lambda _:None),'preflight':types.SimpleNamespace(verify_model=lambda _:None)}):
   with self.assertRaises(ValueError): score.load_runtime(a)
 def test_exclusive_output(self):
  a=self.args(); a.out.mkdir()
  with patch('score.check_fingerprint'):
   with self.assertRaises(FileExistsError): score.validate_args(a)
if __name__=='__main__': unittest.main()
