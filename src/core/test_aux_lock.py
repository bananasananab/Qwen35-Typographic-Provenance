import csv,json,tempfile,unittest
from pathlib import Path
from score_helpers import sha
from aux_common import FIELDS
import lock_v06 as lock
class AuxLockTests(unittest.TestCase):
 def test_a0_full_calibration_and_hash_reject(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); ids=[str(i) for i in range(1000)]; labels={x:i%2 for i,x in enumerate(ids)}
   def ref(x):return {'path':str(x),'sha256':sha(x)}
   def receipt(name,stage,output):
    path=p/name;path.write_text(json.dumps({'status':'ok','exit_code':0,'stage':stage,'outputs':[ref(output)]}));return ref(path)
   pred=p/'scores.csv'
   with pred.open('w',newline='',encoding='utf8') as f:
    w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
    for i,x in enumerate(ids): w.writerow(dict(run_id='typo-defense-v01',arm='A0',seed=0,pipeline='A0',split='val',image_id=x,label=labels[x],view='clean',logit_a=0,logit_b=labels[x],score=labels[x],status='ok',batch_index=i//16,batch_len=min(16,1000-i//16*16),position=i%16))
   from aux_common import replay as make_replay
   with pred.open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
   observed=p/'observed'
   with observed.open('w',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=FIELDS);writer.writeheader();writer.writerows(rows[:16]+rows[-8:])
   replay=p/'replay';make_replay(pred,observed,'A0',0,replay)
   cal=p/'cal';cal.write_text(json.dumps({'pipeline':'A0','seed':0,'threshold':.5,'scores_sha256':sha(pred),'replay_sha256':sha(replay)}))
   e={'seed':0,'tau':.5,'val_predictions':ref(pred),'replay':ref(replay),'calibration':ref(cal),'score_receipt':receipt('sr','score',pred),'observed':ref(observed),'observed_receipt':receipt('obsr','score',observed),'replay_receipt':receipt('rr','replay',replay),'calibration_receipt':receipt('cr','calibration',cal)}
   lock.check_aux('A0',{'status':'locked','calibrations':[e]},ids,labels)
   e['tau']=.4
   with self.assertRaises(ValueError):lock.check_aux('A0',{'status':'locked','calibrations':[e]},ids,labels)
   e['tau']=.5;pred.write_text(pred.read_text()+'tampered')
   with self.assertRaises(ValueError):lock.check_aux('A0',{'status':'locked','calibrations':[e]},ids,labels)
 def test_not_compared_forbids_hard_stop_reason(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);raw=p/'log';raw.write_text('bad replay'); evidence=p/'evidence';evidence.write_text(json.dumps({'status':'not_compared','pipeline':'E','reason':'replay_failure','evidence':{'path':str(raw),'sha256':sha(raw)}}))
   with self.assertRaises(ValueError):lock.check_aux('E',{'status':'not_compared','engineering_evidence':{'path':str(evidence),'sha256':sha(evidence)}},[],{})
if __name__=='__main__':unittest.main()
