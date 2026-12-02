"""Persist all writeback/final vectors and batch-level stopping evidence."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np

def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write_json(path,data):
 with Path(path).open('x',encoding='utf8',newline='\n') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
class Evidence:
 def __init__(self,directory,schema,attempt_id):
  self.root=Path(directory);self.root.mkdir(parents=True,exist_ok=False);self.attempt_id=attempt_id;self.attempted=0;self.sequence=0;self.arrays={}
  for name,spec in schema['arrays'].items():
   a=np.lib.format.open_memmap(self.root/name,mode='w+',dtype=spec['dtype'],shape=tuple(spec['shape']))
   if name.endswith('-valid.npy'):a[:]=0;a.flush()
   self.arrays[name]=a
  for name in ('main-rows.jsonl','main-batches.jsonl','main-timing.jsonl'):
   with (self.root/name).open('x',encoding='utf8') as f:f.flush();os.fsync(f.fileno())
  self.event('attempt_started',None,'started',None)
 def append(self,name,rows):
  with (self.root/name).open('a',encoding='utf8',newline='\n') as f:
   for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
   f.flush();os.fsync(f.fileno())
 def event(self,event,seq,status,reason):
  self.append('main-forward-ledger.jsonl',[{'event':event,'attempt_id':self.attempt_id,'forward_sequence':seq,'batch_execution_id':seq,'timestamp_monotonic_ns':time.monotonic_ns(),'image_forwards_attempted_cumulative':self.attempted,'status':status,'reason':reason}])
 def start(self):
  if self.attempted+4>240000:raise ValueError('main forward budget exhausted')
  self.sequence+=1;self.attempted+=4;self.event('forward_started',self.sequence,'started',None);return self.sequence
 def finish(self,seq,mi,groups,ri,li,ci,actual,final,logits,rows,batch,reason):
  if seq!=self.sequence or len(groups)!=4 or len(rows)!=4:raise ValueError('incomplete batch evidence')
  for i,gi in enumerate(groups):
   index=(mi,gi,ri,li,ci);self.arrays['main-actual-bits.npy'][index]=actual[i];self.arrays['main-final-bits.npy'][index]=final[i];self.arrays['main-logits.npy'][index]=logits[i]
  for name in ('main-actual-bits.npy','main-final-bits.npy','main-logits.npy'):self.arrays[name].flush()
  self.append('main-rows.jsonl',rows);self.append('main-batches.jsonl',[batch])
  mask=self.arrays['main-valid.npy']
  for gi in groups:mask[mi,gi,ri,li,ci]=1
  mask.flush();self.event('forward_completed',seq,'gate_failed' if reason else 'pass',reason)
 def failed(self,seq,batch,reason):self.append('main-batches.jsonl',[batch]);self.event('forward_failed',seq,'forward_failed',reason)
 def close(self,status,reason,preexecution_sha,natural_lock_sha,numerical_lock_sha,peaks):
  self.event('attempt_completed' if status=='pass' else 'attempt_stopped',None,status,reason)
  files=[]
  for p in sorted(self.root.iterdir()):
   if p.is_file() and p.name!='main-result-lock.json':
    a=self.arrays.get(p.name);files.append({'path':p.name,'bytes':p.stat().st_size,'sha256':sha(p),'dtype':None if a is None else a.dtype.str,'shape':None if a is None else list(a.shape)})
  result={'status':status,'attempt_id':self.attempt_id,'preexecution_lock_sha256':preexecution_sha,'natural_lock_sha256':natural_lock_sha,'numerical_result_lock_sha256':numerical_lock_sha,'files':files,'image_forwards_attempted':self.attempted,'forward_attempts':self.sequence,'valid_count':int(self.arrays['main-valid.npy'].sum()),'stop_reason':reason,'torch_cuda_peaks_bytes':peaks}
  write_json(self.root/'main-result-lock.json',result)
  for array in self.arrays.values():array._mmap.close()
  return result
