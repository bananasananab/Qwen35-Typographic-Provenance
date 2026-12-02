import csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import aux_run
class Gate:
 def __init__(self):self.rows=[{'id':str(i),'label':i%2,'source_group_id':'g'+str(i),'generator':'synthetic'} for i in range(24)]
 def open(self,row):return Image.new('RGB',(8,8)), 'unused'
class RunTests(unittest.TestCase):
 def test_score_replay_calibration_chain(self):
  with tempfile.TemporaryDirectory() as d:
   d=Path(d);base=dict(action='score',pipeline='A0',seed=0,split='val',data_root='unused',fonts='unused',model='unused',out=str(d/'scores.csv'))
   with patch('score_erase.check_sources'),patch('aux_run.gate',return_value=Gate()),patch('aux_run.configure_fonts'),patch('score_a0.load_original',return_value=(None,None,None)),patch('score_core.score_batch',side_effect=lambda *args:[(0.,1.,1.) for _ in args[3]]):
    self.assertEqual(aux_run.run(base),24)
    repeat=dict(base,action='score-replay',out=str(d/'observed.csv'));self.assertEqual(aux_run.run(repeat),24)
   aux_run.run(dict(action='replay',pipeline='A0',seed=0,scores=base['out'],observed=repeat['out'],out=str(d/'replay.json')))
   aux_run.run(dict(action='calibrate',pipeline='A0',seed=0,scores=base['out'],replay=str(d/'replay.json'),out=str(d/'cal.json')))
   self.assertEqual(json.loads((d/'replay.json').read_text())['tail_count'],8)
 def test_p_description_mismatch_stops(self):
  from aux_common import score_items,replay
  with tempfile.TemporaryDirectory() as d:
   d=Path(d);items=[({'id':str(i),'label':i%2},'clean',None) for i in range(2)]
   def scorer(text):return lambda _: [dict(status='ok',logit_a=0.,logit_b=1.,score=1.,description=text,description_failed=False)]
   score_items(items,scorer('first'),'P',20261111,'val',d/'a.csv',batch=1)
   score_items(items,scorer('changed'),'P',20261111,'val',d/'b.csv',batch=1)
   with self.assertRaises(ValueError):replay(d/'a.csv',d/'b.csv','P',20261111,d/'replay.json')
if __name__=='__main__':unittest.main()
