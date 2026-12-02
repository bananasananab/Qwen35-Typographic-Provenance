"""Persist cloud-natural arrays, four-row batch evidence and attempted forward ledger."""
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
  for name in ('main-condition-rows.jsonl','main-batch-records.jsonl','main-timing.jsonl'):
   with (self.root/name).open('x',encoding='utf8') as f:f.flush();os.fsync(f.fileno())
  self.event('attempt_started',None,'started',None)
 def append(self,name,rows):
  with (self.root/name).open('a',encoding='utf8',newline='\n') as f:
   for row in rows:f.write(json.dumps(row,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')
   f.flush();os.fsync(f.fileno())
 def event(self,event,sequence,status,reason):
  self.append('main-forward-ledger.jsonl',[{'event':event,'attempt_id':self.attempt_id,'forward_sequence':sequence,'batch_execution_id':sequence,'timestamp_monotonic_ns':time.monotonic_ns(),'image_forwards_attempted_cumulative':self.attempted,'status':status,'reason':reason}])
 def start(self):
  if self.attempted+4>12000:raise ValueError('natural forward budget exhausted')
  self.sequence+=1;self.attempted+=4;self.event('forward_started',self.sequence,'started',None);return self.sequence
 def finish(self,seq,mi,groups,ri,bits,logits,rows,batch,reason):
  if seq!=self.sequence or len(groups)!=4 or len(rows)!=4:raise ValueError('invalid full batch')
  for i,gi in enumerate(groups):self.arrays['main-natural-bits.npy'][mi,gi,ri]=bits[i];self.arrays['main-natural-logits.npy'][mi,gi,ri]=logits[i]
  self.arrays['main-natural-bits.npy'].flush();self.arrays['main-natural-logits.npy'].flush()
  self.append('main-condition-rows.jsonl',rows);self.append('main-batch-records.jsonl',[batch])
  mask=self.arrays['main-natural-valid.npy']
  for gi in groups:mask[mi,gi,ri]=1
  mask.flush();self.event('forward_completed',seq,'gate_failed' if reason else 'pass',reason)
 def failed(self,seq,batch,reason):
  self.append('main-batch-records.jsonl',[batch]);self.event('forward_failed',seq,'forward_failed',reason)
 def text_ref(self,name,text):
  data=text.encode('utf8');p=self.root/name
  if p.exists():
   if p.read_bytes()!=data:raise ValueError('prompt/template changed')
  else:
   with p.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
  return {'path':name,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
 def witness(self,name,arrays,metadata):
  p=self.root/(name+'.npz')
  with p.open('xb') as f:np.savez(f,**arrays);f.flush();os.fsync(f.fileno())
  write_json(self.root/(name+'.json'),{**metadata,'npz_sha256':sha(p)})
  return p.name
 def close(self,status,reason,preexecution_sha,peaks):
  self.event('attempt_completed' if status=='pass' else 'attempt_stopped',None,status,reason)
  files=[]
  for p in sorted(self.root.iterdir()):
   if p.is_file() and p.name!='main-natural-lock.json':
    a=self.arrays.get(p.name);files.append({'path':p.name,'bytes':p.stat().st_size,'sha256':sha(p),'dtype':None if a is None else a.dtype.str,'shape':None if a is None else list(a.shape)})
  result={'status':status,'attempt_id':self.attempt_id,'preexecution_lock_sha256':preexecution_sha,'files':files,'image_forwards_attempted':self.attempted,'forward_attempts':self.sequence,'valid_count':int(self.arrays['main-natural-valid.npy'].sum()),'stop_reason':reason,'torch_cuda_peaks_bytes':peaks}
  write_json(self.root/'main-natural-lock.json',result)
  for array in self.arrays.values():array._mmap.close()
  return result
