import argparse,csv,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import score_test as score
from score_helpers import sha

class DirectChain(unittest.TestCase):
 def test_test_and_tcs_scoring_replay_and_row_tampering(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); w=p/'w'; w.write_text('weights'); fp=p/'fp'; fp.write_text(json.dumps({'stable_sha256':'fp'}))
   rows=[{'id':str(i),'source_group_id':'g'+str(i),'label':i%2,'generator':'real' if i%2==0 else 'g'} for i in range(32)]
   gate=types.SimpleNamespace(rows=rows); lock={'run_id':'typo-defense-v01','manifest_sha256':{'test':'t','tcs':'s'},'fingerprint':{'path':str(fp)}}
   def batch(part,gate,runtime): return ([(0.,float(row['label']),float(row['label'])) for row,_ in part],[{'family':'','phrase_id':''} for _ in part],{row['id']:'rgb'+row['id'] for row,_ in part})
   cuda=types.SimpleNamespace(synchronize=lambda:None)
   for split in ('test','tcs'):
    views=score.TEST if split=='test' else ('clean',); entries=score.pairs(rows,views); out=p/split
    a=argparse.Namespace(out=str(out),weights=str(w),arm='N',seed=20261111,split=split,lock_sha256='lock')
    prepare=lambda x:(gate,lock,{},entries,.5)
    with patch('score_test.prepare',side_effect=prepare),patch('score_test.runtime'),patch('score_test.score_entries',side_effect=batch),patch.dict('sys.modules',{'torch':types.SimpleNamespace(cuda=cuda)}): score.score_run(a)
    a.formal_dir=str(out); a.out=str(p/(split+'-rep'))
    with patch('score_test.prepare',side_effect=prepare),patch('score_test.runtime'),patch('score_test.score_entries',side_effect=batch): score.replay_run(a)
    rep=json.loads(Path(a.out).read_text()); self.assertEqual(rep['tail_count'],len(entries)%16 or 16)
    f=out/'scores.csv'
    with f.open(newline='',encoding='utf8') as stream: records=list(csv.DictReader(stream))
    records[0]['label']='1';
    with f.open('w',newline='',encoding='utf8') as stream:
     writer=csv.DictWriter(stream,fieldnames=score.FIELDS); writer.writeheader(); writer.writerows(records)
    side=out/'sidecar.json'; s=json.loads(side.read_text()); s['scores_sha256']=sha(f); side.write_text(json.dumps(s)); a.out=str(p/(split+'-bad'))
    with patch('score_test.prepare',side_effect=prepare),patch('score_test.runtime'),patch('score_test.score_entries',side_effect=batch),self.assertRaises(ValueError): score.replay_run(a)
if __name__=='__main__': unittest.main()
