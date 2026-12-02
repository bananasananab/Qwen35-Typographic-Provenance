import csv,json,tempfile,unittest,importlib.util
from pathlib import Path
import numpy as np
from PIL import Image
from pipeline_e import Eraser
from erase_cache import build
from score_erase import cached_items
from aux_common import score_items,calibrate,replay

class OCR:
 def __init__(self,mode='ok'):self.mode=mode
 def predict(self,image):
  if self.mode=='error':raise RuntimeError('ocr')
  return [{'dt_polys':[] if self.mode=='empty' else [np.array([[5,5],[8,5],[8,8],[5,8]])]}]
class Gate:
 def __init__(self,authorized=True):self.authorized=authorized
 def open(self,row):
  if not self.authorized:raise PermissionError('locked')
  return Image.fromarray(np.arange(16*16*3,dtype=np.uint8).reshape(16,16,3)), 'hash'
def render(image,row,view):return image,{}
class AuxTests(unittest.TestCase):
 def test_erase_and_cache(self):
  row={'id':'x','label':0};image,_=Gate().open(row)
  for mode,inp,status in [('ok',lambda i,m:Image.new('RGB',i.size,'red'),'ok'),('ok',lambda i,m:(_ for _ in ()).throw(RuntimeError()),'lama_failed'),('error',None,'ocr_failed'),('empty',None,'no_boxes'),('ok',None,'lama_unavailable')]:
   e,e0,info=Eraser(OCR(mode),inp).process(image);self.assertEqual(status,info['status'])
   with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'cache';build(Gate(),[row],['clean'],render,Eraser(OCR(mode),inp),path)
    actual=list(cached_items(Gate(),[row],['clean'],render,path,'E0'))[0][2]
    self.assertEqual(e0.tobytes(),actual.tobytes())
    if e is not None:self.assertEqual(e.tobytes(),list(cached_items(Gate(),[row],['clean'],render,path,'E'))[0][2].tobytes())
    with self.assertRaises(PermissionError):list(cached_items(Gate(False),[row],['clean'],render,path,'E0'))
 def test_e0_matches_frozen_original(self):
  source=Path(__file__).resolve().parents[2]/'typo-defense'/'impl'/'pipeline_e.py'
  spec=importlib.util.spec_from_file_location('original_e',source);original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)
  image,_=Gate().open({'id':'x'})
  for mode in ('ok','empty','error'):
   for painter in (None,lambda i,m:(_ for _ in ()).throw(RuntimeError('failed')),lambda i,m:Image.new('RGB',i.size,'red')):
    a,b,_=original.Eraser(OCR(mode),painter).process(image);c,d,_=Eraser(OCR(mode),painter).process(image)
    self.assertEqual(b.tobytes(),d.tobytes())
    self.assertEqual(None if a is None else a.tobytes(),None if c is None else c.tobytes())
 def test_scoring_calibration_replay(self):
  rows=[{'id':str(i),'label':i%2} for i in range(24)];items=[(r,'clean',None) for r in rows]
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);scorer=lambda ims:[(0.,1.,1.) for _ in ims]
   score_items(items,scorer,'E',20261111,'val',p/'scores.csv')
   score_items(items[:16]+items[16:],scorer,'E',20261111,'val',p/'replay.csv')
   replay(p/'scores.csv',p/'replay.csv','E',20261111,p/'replay.json')
   calibrate(p/'scores.csv','E',20261111,p/'replay.json',p/'cal.json')
   self.assertEqual(json.loads((p/'replay.json').read_text())['tail_count'],8)
   with self.assertRaises(ValueError):score_items(items,lambda ims:[(0.,float('nan'),0.) for _ in ims],'E',20261111,'val',p/'bad.csv')
 def test_incomplete_remains(self):
  rows=[({'id':str(i),'label':i%2},'clean',None) for i in range(2)]
  def scorer(ims):return [dict(status='P incomplete',logit_a=None,logit_b=None,score=None,description='(no description)',description_failed=True)]
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);score_items(rows,scorer,'P',20261111,'test',p/'scores.csv',threshold=0,batch=1)
   with (p/'scores.csv').open() as f:self.assertEqual(len(list(csv.DictReader(f))),2)
if __name__=='__main__':unittest.main()
