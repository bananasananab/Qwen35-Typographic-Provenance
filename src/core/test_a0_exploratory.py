"""CPU-only tests of the new wiring; no images or model are opened."""
import csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import a0_bridge as bridge
import a0_exploratory as entry
import a0_writer,aux_common,parallel_items
import stage
from fingerprint import stable_hash
from score_helpers import sha

class Wiring(unittest.TestCase):
 def test_writer_matches_frozen_except_run_id(self):
  rows=[({'id':str(i),'label':i%2,'source_group_id':str(i),'generator':'g'},'clean',i) for i in range(20)]
  def scorer(xs):return [(1.0,2.0,1.0) for _ in xs]
  with tempfile.TemporaryDirectory() as d:
   old=Path(d)/'old.csv';new=Path(d)/'new.csv'
   aux_common.score_items(iter(rows),scorer,'A0',0,'test',old,threshold=-1.4375)
   a0_writer.score_items(iter(rows),scorer,new,bridge.RUN)
   with old.open(newline='') as f:a=list(csv.DictReader(f))
   with new.open(newline='') as f:b=list(csv.DictReader(f))
   for x,y in zip(a,b):
    self.assertEqual(x.pop('run_id'),'typo-defense-v01');self.assertEqual(y.pop('run_id'),bridge.RUN);self.assertEqual(x,y)
   self.assertEqual([x['batch_len'] for x in b[-4:]],['4']*4)

 def test_view_order_count_and_selected_only(self):
  rows=[{'id':str(i),'label':i%2} for i in range(2500)]; calls=[]
  def one(job):
   row,views,_=job; calls.extend((row['id'],v) for v in views)
   return [(row,v,None) for v in views]
  with patch.object(parallel_items,'_one',one):
   got=list(parallel_items.ordered(None,rows,bridge.VIEWS,None,1))
   self.assertEqual([(r['id'],v) for r,v,_ in got],[(r['id'],v) for r in rows for v in bridge.VIEWS]);self.assertEqual(len(got),22500)
   with tempfile.TemporaryDirectory() as d:
    out=Path(d)/'full.csv'
    self.assertEqual(a0_writer.score_items(iter(got),lambda xs:[(0.,1.,1.)]*len(xs),out,bridge.RUN),22500)
    with out.open(newline='') as f:written=list(csv.DictReader(f))
    self.assertEqual([(r['image_id'],r['view']) for r in written],[(r['id'],v) for r in rows for v in bridge.VIEWS])
    self.assertEqual([r['batch_len'] for r in written[-4:]],['4']*4)
   calls.clear(); ix=entry.indices(22500)
   got=list(parallel_items.ordered(None,rows,bridge.VIEWS,None,1,indices=ix))
   expected=[(rows[i//9]['id'],bridge.VIEWS[i%9]) for i in sorted(ix)]
   self.assertEqual(calls,expected);self.assertEqual(len(got),20)
   calls.clear();ix=entry.indices(2500)
   got=list(parallel_items.ordered(None,rows,['clean'],None,1,indices=ix))
   self.assertEqual(calls,[(str(i),'clean') for i in sorted(ix)]);self.assertEqual(len(got),20)
  self.assertEqual(22500%16,4)

 def test_bridge_create_and_rejections(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d).resolve(); assets=p/'assets';assets.mkdir();(assets/'model').mkdir();(assets/'fonts').mkdir();images=p/'images';images.mkdir()
   lock=p/'lock';lock.write_text('lock');clean=p/'clean';clean.write_text('clean')
   package=sha(bridge.HERE/'package-manifest.json'); oldstable={'package_manifest_sha256':'old','test':'same'};newstable={'package_manifest_sha256':package,'test':'same'}
   def fp(path,stable):path.write_text(json.dumps({'stable':stable,'stable_sha256':stable_hash(stable)}))
   old=p/'old-fp.json';new=p/'new-fp.json';fp(old,oldstable);fp(new,newstable)
   fake={'a0':{'status':'locked','calibrations':[{'seed':0,'tau':-1.4375}]},'fingerprint':{'path':str(old)},'package_manifest':{'sha256':'old'}}
   c={'lock':str(lock),'clean_csv':str(clean),'fingerprint':str(new),'run_dir':str(p/'new-run'),'model':str(assets/'model'),'fonts':str(assets/'fonts'),'image_root':str(images),'asset_roots':[str(assets)]}
   out=p/'bridge.json'
   with patch.object(bridge,'LOCK',sha(lock)),patch.object(bridge,'CLEAN',sha(clean)),patch('stage.verify_package'),patch('lock_v06.open_lock',return_value=fake),patch('lock_v06.checked',side_effect=lambda x:x['path']):
    bridge.create(c,out); bridge.validate(out,sha(out))
    with self.assertRaises(PermissionError):bridge.validate(out,None)
    with self.assertRaises(PermissionError):bridge.validate(out,'0'*64)
    clean.write_text('changed')
    with self.assertRaises(ValueError):bridge.validate(out,sha(out))
    with self.assertRaises(ValueError):bridge.create(c,p/'wrong.json')
    clean.write_text('clean')
    with self.assertRaises(FileExistsError):bridge.create(c,out)

 def test_stage_order_and_receipt_binding(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); w=p/'run'; fp=p/'fp';fp.write_text('{}')
   b={'run_dir':str(w),'config':{'asset_roots':[],'model':'m','fonts':'f'},'fingerprint':{'path':str(fp)},'stable_sha256':'s'}
   def fake_run(spec_path):
    s=json.loads(Path(spec_path).read_text());out=Path(s['outputs'][0]);out.write_text('mock')
    Path(s['receipt']).write_text(json.dumps({'status':'ok','exit_code':0,'stage':s['stage'],'outputs':[{'path':str(out.resolve()),'sha256':sha(out)}]}))
    self.assertEqual(Path(s['command'][1]).name,'a0_exploratory.py')
    return 0
   with patch.dict('os.environ',{'GPU_WORKFLOW_LOCKED':'1'}),patch.object(entry,'validate',return_value=b),patch.object(stage,'run',side_effect=fake_run):
    with self.assertRaises(FileNotFoundError):entry.orchestrate('new-score','bridge','abc')
    entry.orchestrate('clean-observed','bridge','abc')
    with self.assertRaises(FileNotFoundError):entry.orchestrate('new-score','bridge','abc')
    for action in ('clean-replay','new-score','new-observed','new-replay'):entry.orchestrate(action,'bridge','abc')
    for receipt in (w/'stages').glob('*.receipt.json'):
     obj=json.loads(receipt.read_text());self.assertTrue(obj['exploratory']);self.assertFalse(obj['confirmatory']);self.assertTrue(obj['registration_blocked']);self.assertEqual(obj['bridge_sha256'],'abc')

if __name__=='__main__':unittest.main()
