import argparse, json, tempfile, types, unittest
from pathlib import Path
from unittest.mock import patch
import calibrate, replay, score, stage
from score_helpers import sha, check_weight
from workflow import SEEDS

class ChainTests(unittest.TestCase):
 def test_six_complete_chains(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); ids=[str(i) for i in range(1000)]; rows=[{'id':x,'label':i%2} for i,x in enumerate(ids)]
   reg=root/'registration.json'; decision=root/'decision.json'; reg.write_text(json.dumps({'stable_fingerprint_sha256':'a'*64,'package_sha256':'b'*64})); decision.write_text(json.dumps({'batch_star':16}))
   cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda:None,synchronize=lambda:None,max_memory_allocated=lambda:1,max_memory_reserved=lambda:2,get_device_properties=lambda _:types.SimpleNamespace(total_memory=100))
   def gen(part,views,batch,runtime,timing):
    for i,row in enumerate(part):
     value=float(row['label']); yield row,'clean',0.,value,value,i//batch,min(batch,len(part)-i//batch*batch),i%batch
   def run_stage(label,kind,outputs,prereqs,fn):
    receipt=root/(label+'.receipt.json'); spec=root/(label+'.spec.json')
    spec.write_text(json.dumps({'stage':kind,'receipt':str(receipt),'outputs':[str(x) for x in outputs],'prerequisites':[{'path':str(x),'sha256':sha(x)} for x in prereqs],'asset_roots':[str(root)],'command':['synthetic'],'fingerprint':{}}))
    def call(*args,**kwargs): fn(); return types.SimpleNamespace(returncode=0)
    with patch('stage.verify_package'),patch('stage.fingerprint_check'),patch('stage.gpu_name',return_value=None),patch('stage.subprocess.run',side_effect=call): self.assertEqual(stage.run(spec),0)
    return receipt
   with patch('score.check_fingerprint',return_value=('a'*64,'b'*64)),patch('score.select_rows',return_value=rows),patch('score.iter_scores',side_effect=gen),patch('replay.fixed_ids',return_value=ids),patch('calibrate.fixed_ids',return_value=ids),patch.dict('sys.modules',{'torch':types.SimpleNamespace(cuda=cuda),'render_views':types.SimpleNamespace(SMOKE=('clean',))}):
    for arm in ('T','N'):
     for seed in SEEDS:
      name=f'{arm}-{seed}'; weight=root/(name+'.pt'); log=root/(name+'.log')
      def train(): weight.write_bytes(name.encode()); log.write_text('synthetic')
      tr=run_stage(name+'-train','train',[weight,log],[],train)
      def load_runtime(a):
       check_weight({'arm':arm,'seed':seed,'steps':1250},seed,sha(weight),json.loads(tr.read_text()),weight,arm); return None
      run_id=f'typo-defense-{arm.lower()}-v01'; out=root/(name+'-val'); rep=root/(name+'-replay.json'); cal=root/(name+'-cal.json')
      a=argparse.Namespace(model='model',data_root='data',fonts='fonts',weights=str(weight),no_adapter=False,old_weights=None,ids=None,batch_size=16,views='clean',out=out,formal_val=True,seed=seed,train_receipt=str(tr),registration=str(reg),decision=str(decision),run_id=run_id,fingerprint='synthetic',arm=arm)
      with patch('score.load_runtime',side_effect=load_runtime):
       sr=run_stage(name+'-score','score',[out/'scores.csv',out/'sidecar.json',out/'metadata.json'],[tr],lambda:score.execute(a))
       a.formal_dir=str(out); a.out=rep
       rr=run_stage(name+'-replay','replay',[rep],[tr,sr],lambda:replay.execute(a))
       run_stage(name+'-cal','calibration',[cal],[tr,sr,rr],lambda:calibrate.calibrate(arm,seed,run_id,out,rep,tr,sr,rr,cal))
      result=json.loads(cal.read_text()); self.assertEqual(result['threshold'],.5); self.assertEqual(result['arm'],arm); self.assertEqual(result['seed'],seed)
      self.assertEqual(json.loads(rep.read_text())['tail_count'],8)

if __name__=='__main__': unittest.main()
