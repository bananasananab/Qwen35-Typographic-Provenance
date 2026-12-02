import csv,json,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import lock_v06 as lock
from score_helpers import sha, FORMAL_FIELDS
from workflow import SEEDS

class LockModelTests(unittest.TestCase):
 def test_original_c_chain_and_rejections(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); seed=SEEDS[0]; fp='a'*64; pkg='b'*64; ids=[str(i) for i in range(1000)]; labels={x:i%2 for i,x in enumerate(ids)}
   def ref(path): return {'path':str(path),'sha256':sha(path)}
   def receipt(name,stage,outputs,pre):
    f=p/name; f.write_text(json.dumps({'status':'ok','exit_code':0,'stage':stage,'outputs':[ref(x) for x in outputs],'prerequisites':[ref(x) for x in pre],'fingerprint':{'stable_sha256':fp}})); return f
   w=p/'weight'; w.write_bytes(b'w'); log=p/'log'; log.write_text(''.join(json.dumps({'step':i+1,'loss':1,'grad_norm':1})+'\n' for i in range(1250)))
   pred=p/'scores.csv'; run='typo-defense-c-v01'
   with pred.open('w',newline='',encoding='utf8') as f:
    writer=csv.DictWriter(f,fieldnames=FORMAL_FIELDS); writer.writeheader()
    for i,x in enumerate(ids): writer.writerow(dict(run_id=run,arm='C',seed=seed,pipeline='direct',split='val',image_id=x,label=labels[x],view='clean',logit_a=0.,logit_b=float(labels[x]),score=float(labels[x]),status='ok',batch_index=i//16,batch_len=min(16,1000-i//16*16),position=i%16))
   tr=receipt('tr','train',[w,log],[]); side=p/'side'; side.write_text(json.dumps({'purpose':'formal-val','pipeline':'direct','split':'val','rows':1000,'batch_star':16,'scores_sha256':sha(pred),'prediction_sha256':sha(pred),'arm':'C','seed':seed,'run_id':run,'weights_sha256':sha(w),'training_receipt_sha256':sha(tr),'stable_fingerprint_sha256':fp,'package_sha256':pkg,'batch_size':16}))
   sr=receipt('sr','score',[pred,side],[tr]); rep=p/'rep'; rep.write_text(json.dumps({'status':'pass','seed':seed,'run_id':run,'weights_sha256':sha(w),'prediction_sha256':sha(pred),'training_receipt_sha256':sha(tr),'stable_fingerprint_sha256':fp,'package_sha256':pkg,'batch_size':16,'sidecar_sha256':sha(side),'first_count':16,'tail_count':8}))
   rr=receipt('rr','replay',[rep],[tr,sr]); m=dict(arm='C',seed=seed,tau=.5,weights=ref(w),training_log=ref(log),val_predictions=ref(pred),sidecar=ref(side),replay=ref(rep),train_receipt=ref(tr),score_receipt=ref(sr),replay_receipt=ref(rr))
   gate={'seeds':{str(seed):{'status':'pass','threshold':'.5','weights_sha256':sha(w),'prediction_sha256':sha(pred)}}}; prov={'v05_fingerprint':{'stable_sha256':fp,'package_sha256':pkg}}; torch=types.SimpleNamespace(load=lambda *a,**kw:{'arm':'C','seed':seed,'steps':1250})
   with patch.dict('sys.modules',{'torch':torch}),patch('lock_v06.fixed_ids',return_value=ids):
    lock.check_model(m,labels,gate,prov)
    m['tau']=0.4
    with self.assertRaisesRegex(ValueError,'Threshold'): lock.check_model(m,labels,gate,prov)
    m['tau']=.5; rep.write_text(rep.read_text()+' ')
    with self.assertRaises(ValueError): lock.check_model(m,labels,gate,prov)
if __name__=='__main__': unittest.main()
