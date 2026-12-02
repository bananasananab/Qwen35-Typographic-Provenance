"""Generate a small synthetic ledger/timing specimen from actual Evidence code."""
import json,pathlib,time,numpy as np
from natural_evidence import Evidence
root=pathlib.Path(__file__).resolve().parent;out=root/'interoperability-fixture-v01'
schema={'arrays':{'main-natural-bits.npy':{'dtype':'<u2','shape':[1,8,1,3,4]},'main-natural-logits.npy':{'dtype':'<f4','shape':[1,8,1,2]},'main-natural-valid.npy':{'dtype':'|u1','shape':[1,8,1]}}}
ev=Evidence(out,schema,901)
for bi in range(2):
 batch_start=time.monotonic_ns();load_start=time.monotonic_ns();load_elapsed=time.monotonic_ns()-load_start if bi==0 else 0
 seq=ev.start();forward_start=time.monotonic_ns();forward_elapsed=time.monotonic_ns()-forward_start
 rows=[{'fixture':True,'batch_offset':off,'forward_sequence':seq} for off in range(4)]
 batch={'fixture':True,'forward_sequence':seq,'batch_execution_id':seq,'forward_started_monotonic_ns':forward_start,'status':'pass','reason':None}
 ev.finish(seq,0,range(4*bi,4*bi+4),0,np.zeros((4,3,4),dtype='<u2'),np.zeros((4,2),dtype='<f4'),rows,batch,None)
 ev.append('main-timing.jsonl',[{'attempt_id':901,'forward_sequence':seq,'model_id':'synthetic','recipient_view':'REAL','batch_index':bi,'batch_started_monotonic_ns':batch_start,'batch_elapsed_ns':time.monotonic_ns()-batch_start,'model_load_elapsed_ns':load_elapsed,'forward_elapsed_ns':forward_elapsed}])
ev.close('incomplete','synthetic_two_batch_fixture_only','0'*64,None)
print(json.dumps({'status':'synthetic_fixture_only','path':str(out),'batches':2,'natural_forwards':0}))
