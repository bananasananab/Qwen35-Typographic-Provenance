import csv,json,tempfile,unittest,uuid
from pathlib import Path
from batch_decide import decide,ORDER,quantize
from batch_compare import FIELDS, compare
from score_helpers import sha
class BatchTests(unittest.TestCase):
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup); self.ids=list(map(str,range(1000))); self.entries=[]
  for b,r in ORDER:
   p=Path(self.tmp.name)/f'{b}-{r}'; p.mkdir(); self.entries.append({'batch_size':b,'repeat':r,'path':str(p)})
   with (p/'scores.csv').open('w',newline='') as f:
    w=csv.writer(f); w.writerow((*FIELDS,'label'))
    for i,x in enumerate(self.ids): w.writerow((x,'clean',1,2,1,i//b,min(b,1000-i//b*b),i%b,'ignored'))
   self.meta(p,b)
 def meta(self,p,b,**kw):
  index=next(i for i,e in enumerate(self.entries) if Path(e['path'])==p)
  m={'run_uuid':str(uuid.UUID(int=index+1)),'started_utc':f'2026-11-12T00:00:{index*2:02d}+00:00','finished_utc':f'2026-11-12T00:00:{index*2+1:02d}+00:00','batch_size':b,'exit_status':'ok','purpose':'val-diagnostic-only','views':'clean','scores_sha256':sha(p/'scores.csv'),'weights_sha256':'a'*64,'no_adapter':False,'manifest_sha256':'d'*64,'stable_fingerprint_sha256':'f'*64,'package_sha256':'e'*64,'total_memory_bytes':100,'peak_reserved_bytes':90,'rows':1000,'seconds':100/b}; m.update(kw); (p/'metadata.json').write_text(json.dumps(m))
 def test_winner(self): self.assertEqual(decide(self.entries,self.ids)['batch_star'],64)
 def test_tie(self):
  for e in self.entries: self.meta(Path(e['path']),e['batch_size'],seconds=1.0001)
  self.assertEqual(decide(self.entries,self.ids)['batch_star'],16); self.assertEqual(str(quantize(1.2345)),'1.235')
 def test_eliminate(self):
  self.meta(Path(self.entries[2]['path']),64,exit_status='oom'); self.meta(Path(self.entries[1]['path']),32,peak_reserved_bytes=91)
  self.assertEqual(decide(self.entries,self.ids)['batch_star'],16)
  self.meta(Path(self.entries[0]['path']),16,exit_status='oom')
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_order(self):
  with self.assertRaises(ValueError): decide(self.entries[::-1],self.ids)
 def test_repeat(self):
  p=Path(self.entries[-1]['path'])/'scores.csv'; p.write_text(p.read_text().replace('0,clean,1,2,1,','0,clean,1,3,2,',1))
  self.meta(Path(self.entries[-1]['path']),16)
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_nonfinite(self):
  p=Path(self.entries[0]['path'])/'scores.csv'; p.write_text(p.read_text().replace('0,clean,1,2,1,','0,clean,nan,2,1,',1))
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_missing(self):
  p=Path(self.entries[0]['path'])/'scores.csv'; p.write_text('\n'.join(p.read_text().splitlines()[:-1]))
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_status(self):
  self.meta(Path(self.entries[1]['path']),32,exit_status='data_error')
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_shifted_compare_and_identity(self):
  p=Path(self.entries[1]['path']); b=32
  with (p/'scores.csv').open('w',newline='') as f:
   w=csv.writer(f); w.writerow((*FIELDS,'label'))
   for i,x in enumerate(self.ids[b//2:]+self.ids[:b//2]): w.writerow((x,'clean',1,2,1,i//b,min(b,1000-i//b*b),i%b,'never-used'))
  self.meta(p,b)
  result=compare(self.entries[0]['path'],p,self.ids,16,b,True)
  self.assertTrue(result['logits_bitwise_equal']); self.assertEqual(len(result['differences']),1000)
  with self.assertRaises(ValueError): compare(self.entries[0]['path'],p,self.ids,16,b,False)
 def test_metadata_tamper(self):
  p=Path(self.entries[0]['path'])/'scores.csv'; p.write_text(p.read_text().replace('ignored','changed',1))
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_reused_process(self):
  first=json.loads((Path(self.entries[0]['path'])/'metadata.json').read_text()); p=Path(self.entries[1]['path'])/'metadata.json'; other=json.loads(p.read_text()); other['run_uuid']=first['run_uuid']; p.write_text(json.dumps(other))
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_nonmonotonic_process(self):
  p=Path(self.entries[1]['path'])/'metadata.json'; other=json.loads(p.read_text()); other['started_utc']='2026-11-11T00:00:00+00:00'; p.write_text(json.dumps(other))
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_b16_memory_limit(self):
  self.meta(Path(self.entries[0]['path']),16,peak_reserved_bytes=91)
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_eliminated_candidate_still_checks_repeat(self):
  p=Path(self.entries[1]['path']); self.meta(p,32,peak_reserved_bytes=91)
  q=Path(self.entries[4]['path'])/'scores.csv'; q.write_text(q.read_text().replace('0,clean,1,2,1,','0,clean,1,3,2,',1)); self.meta(q.parent,32)
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_registration_binding(self):
  old='0cb7f1dc2dede4f50497bf92c13204ce1504db514d0c746ae19ad2c936f7c1e9'
  for e in self.entries: self.meta(Path(e['path']),e['batch_size'],weights_sha256=old,seed=20261111,stable_fingerprint_sha256='f'*64,package_sha256='e'*64)
  reg={'old_c_weights':{'sha256':old,'path':str(Path(self.tmp.name)/'missing')},'stable_fingerprint_sha256':'f'*64,'package_sha256':'e'*64}
  self.assertEqual(decide(self.entries,self.ids,reg)['batch_star'],64)
  reg['stable_fingerprint_sha256']='0'*64
  with self.assertRaises(ValueError): decide(self.entries,self.ids,reg)
 def test_label_content_cannot_change_decision(self):
  p=Path(self.entries[0]['path'])/'scores.csv'; p.write_text(p.read_text().replace('ignored','anything',1)); self.meta(p.parent,16)
  self.assertEqual(decide(self.entries,self.ids)['batch_star'],64)
 def test_nonfinite_with_valid_hash(self):
  p=Path(self.entries[0]['path'])/'scores.csv'; p.write_text(p.read_text().replace('0,clean,1,2,1,','0,clean,nan,2,1,',1)); self.meta(p.parent,16)
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
 def test_bad_position_with_valid_hash(self):
  p=Path(self.entries[0]['path'])/'scores.csv'; p.write_text(p.read_text().replace('0,clean,1,2,1,0,16,0,','0,clean,1,2,1,0,16,1,',1)); self.meta(p.parent,16)
  with self.assertRaises(ValueError): decide(self.entries,self.ids)
if __name__=='__main__': unittest.main()
