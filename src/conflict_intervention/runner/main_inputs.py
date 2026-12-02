"""Input and target comparisons against locked same-cloud natural and new candidates."""
import hashlib,json,pathlib
import numpy as np
import bridge_core as core

def sha(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_batch(tensors,record,entries,prompt,prompt_text,natural_root):
 arrays={k:np.ascontiguousarray(v.detach().cpu().numpy()) for k,v in tensors.items()}
 legacy,actual,legacy_hash,canonical=core.input_hashes(arrays)
 if legacy!=record['processor_tensor_metadata'] or actual!=record['actual_processor_tensor_metadata'] or legacy_hash!=record['legacy_processor_inputs_sha256'] or canonical!=record['canonical_processor_inputs_sha256']:
  raise ValueError('processor input differs from cloud natural batch')
 if [x['pixel_sha256'] for x in entries]!=record['render_pixel_hashes']:raise ValueError('rendered pixels differ from cloud natural')
 natural_root=pathlib.Path(natural_root)
 for key,text in (('prompt_bytes_ref',prompt_text),('template_bytes_ref',prompt)):
  ref=record[key];path=natural_root/ref['path'];data=text.encode('utf8')
  if len(data)!=ref['bytes'] or hashlib.sha256(data).hexdigest()!=ref['sha256'] or path.read_bytes()!=data:raise ValueError('prompt/template differs from cloud natural')
 witness=record['witness_carrier_ref']
 if witness is not None:
  path=natural_root/witness;side=json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
  if sha(path)!=side['npz_sha256'] or side['tensors']!=actual or side['legacy_processor_tensor_metadata']!=legacy:raise ValueError('natural witness metadata mismatch')
  with np.load(path,allow_pickle=False) as data:
   if set(data.files)!=set(arrays) or any(data[k].dtype!=v.dtype or data[k].shape!=v.shape or not np.array_equal(data[k],v) for k,v in arrays.items()):raise ValueError('natural witness payload mismatch')
 return legacy,actual,legacy_hash,canonical,witness

def target(natural,parent,patches,mi,groups,ri,li,condition):
 kind=condition['kind'];dose=condition['dose'];sign=condition['sign']
 if kind in ('self','F'):
  donor=ri if kind=='self' else 1-ri
  return np.stack([natural[mi,gi,donor,li] for gi in groups])
 di=(14,16).index(dose);si=(-1,1).index(sign);ki=('Q','random').index(kind)
 return np.stack([core.candidate(parent,(mi,gi,li,ri,di,si,ki),patches) for gi in groups])


def verify_virtual(parent,patches,pair_root,expected):
 slots=[int(x['slot']) for x in patches]
 if slots!=sorted(set(slots)):raise ValueError('pair slots not sorted/unique')
 records={int(x['slot']):x for x in patches if x['patch'] is not None};seen=set();h=hashlib.sha256()
 flat=parent.reshape((-1,parent.shape[-1]))
 for slot,base in enumerate(flat):
  record=records.get(slot)
  if record is None:vector=np.asarray(base,dtype='<u2')
  else:
   index=tuple(int(v) for v in record['index'])
   if int(np.ravel_multi_index(index,parent.shape[:-1]))!=slot:raise ValueError('pair slot/index mismatch')
   vector=core.candidate(parent,index,[record]);saved=np.load(pathlib.Path(pair_root)/record['patch']['final_vector_file'],allow_pickle=False)
   if saved.dtype.str!='<u2' or saved.shape!=vector.shape or not np.array_equal(saved,vector):raise ValueError('saved pair vector mismatch')
   seen.add(slot)
  h.update(vector.tobytes(order='C'))
 if seen!=set(records) or h.hexdigest()!=expected:raise ValueError('virtual bitstream mismatch')
 return h.hexdigest()


def gate(kind,observed,layer_index,logits,old,old_logits,target,prewrite):
 if np.any((observed & 0x7f80)==0x7f80):return 'nonfinite_states'
 return core.gate(kind,observed[:,[layer_index,2]],logits,old,old_logits,target,prewrite)
