import csv, hashlib, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import heldout_manifest as hm
import score_test as st
import lock_v06 as lv
from score_helpers import sha

class Tests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.p=Path(self.tmp.name)
  self.rows=[]
  for i in range(2):
   f=self.p/(str(i)+'.png'); Image.new('RGB',(448,448),(i,0,0)).save(f)
   self.rows.append({'id':str(i),'split':'test','image_path':'data/typo-defense/images/'+f.name,'processed_sha256':sha(f),'original_rgb_sha256':'not-processed','source_group_id':'g'+str(i),'generator':'real','source':'fixture','label':i})
  self.man=self.p/'manifest.jsonl'; self.man.write_text(''.join(json.dumps(x)+'\n' for x in self.rows)); reg=self.p/'assets-reg.json';reg.write_text(json.dumps({'image_root':str(self.p)}));self.lock={'assets_registration':{'path':str(reg),'sha256':sha(reg)},'manifests':{'test':{'path':str(self.man),'sha256':sha(self.man)}}}
 def gate(self):
  with patch('heldout_manifest.open_lock',return_value=self.lock),patch.dict(hm.COUNTS,{'test':2}): return hm.PixelGate('test','lock','reg',self.p)
 def test_prelock_fails_before_image_open(self):
  with patch('heldout_manifest.open_lock',side_effect=PermissionError('locked')),patch('PIL.Image.open',side_effect=AssertionError('opened')):
   with self.assertRaises(PermissionError): hm.PixelGate('test','lock','bad',self.p)
 def test_asset_lock_is_checked_once_not_per_image(self):
  with patch('heldout_manifest.open_lock',return_value=self.lock) as opened,patch.dict(hm.COUNTS,{'test':2}):
   gate=hm.PixelGate('test','lock','registered',self.p);gate.open(self.rows[0]);gate.open(self.rows[1]);self.assertEqual(opened.call_count,1)
 def test_rgb_and_bad_hash(self):
  gate=self.gate(); image,digest=gate.open(self.rows[0]); self.assertEqual(digest,hashlib.sha256(image.tobytes()).hexdigest())
  (self.p/'0.png').write_bytes(b'changed')
  with self.assertRaises(ValueError): gate.open(self.rows[0])
 def test_bad_label_and_duplicate(self):
  for changed in ([{**self.rows[0],'label':2},self.rows[1]],[self.rows[0],self.rows[0]]):
   self.man.write_text(''.join(json.dumps(x)+'\n' for x in changed)); self.lock['manifests']['test']['sha256']=sha(self.man)
   with self.assertRaises(ValueError): self.gate()
 def test_views_and_strict_threshold(self):
  pairs=st.pairs(self.rows,st.TEST); self.assertEqual(len(pairs),26); self.assertEqual([v for _,v in pairs[:13]],list(st.TEST))
  out=st.record(self.rows[0],'clean',{},(1.,2.,1.),'T',20261111,'test',1.,0,26)
  self.assertEqual(out['pred'],0); self.assertEqual(out['batch_len'],16)
  self.assertEqual(st.record(self.rows[1],'clean',{},(1.,2.,1.),'T',20261111,'test',0.,25,26)['batch_len'],10)
 def test_unregistered_lock(self):
  path=self.p/'locks.json'; path.write_text('{}'); path.with_suffix('.sha256').write_text(sha(path))
  with self.assertRaises(PermissionError): lv.open_lock(path,'0'*64)
 def test_aux_missing_or_bad_seed(self):
  with self.assertRaises(ValueError): lv.check_aux('E',{'status':'locked','calibrations':[]},[],{})
  with self.assertRaises(ValueError): lv.check_aux('A0',{'status':'not_compared'},[],{})
 def test_replay_real_cpu_pipeline(self):
  gate=self.gate(); entries=st.pairs(gate.rows,st.TEST); values=lambda es,g,r: ([(0.,float(row['label']),float(row['label'])) for row,_ in es],[{'family':'','phrase_id':''} for _ in es],{row['id']:hashlib.sha256(g.open(row)[0].tobytes()).hexdigest() for row,_ in es})
  out=self.p/'formal'; out.mkdir(); weight=self.p/'w'; weight.write_text('w'); tau=.5; lock={'run_id':'typo-defense-v01','manifest_sha256':{'test':sha(self.man)}}
  import argparse
  a=argparse.Namespace(arm='T',seed=20261111,split='test',weights=str(weight),lock_sha256='lockhash',formal_dir=str(out),out=self.p/'replay')
  rgb={r['id']:hashlib.sha256(gate.open(r)[0].tobytes()).hexdigest() for r in self.rows}; (out/'rgb-hashes.json').write_text(json.dumps(rgb))
  with (out/'scores.csv').open('w',newline='',encoding='utf8') as f:
   writer=csv.DictWriter(f,fieldnames=st.FIELDS); writer.writeheader()
   for i,(row,view) in enumerate(entries): writer.writerow(st.record(row,view,{},(0.,float(row['label']),float(row['label'])),'T',a.seed,'test',tau,i,len(entries)))
  side={'status':'ok','run_id':lock['run_id'],'arm':a.arm,'seed':a.seed,'split':'test','pipeline':'direct','batch_size':16,'rows':len(entries),'weights_sha256':sha(weight),'lock_sha256':'lockhash','manifest_sha256':sha(self.man),'scores_sha256':sha(out/'scores.csv'),'rgb_sha256':sha(out/'rgb-hashes.json')}; (out/'sidecar.json').write_text(json.dumps(side))
  with patch('score_test.prepare',return_value=(gate,lock,{},entries,tau)),patch('score_test.runtime'),patch('score_test.score_entries',side_effect=values): st.replay_run(a)
  self.assertEqual(json.loads(a.out.read_text())['tail_count'],10)
  a.out=self.p/'bad'; changed=lambda es,g,r: ([(1.,2.,1.)]*len(es),[{}]*len(es),{})
  with patch('score_test.prepare',return_value=(gate,lock,{},entries,tau)),patch('score_test.runtime'),patch('score_test.score_entries',side_effect=changed),self.assertRaises(ValueError): st.replay_run(a)
if __name__=='__main__': unittest.main()
