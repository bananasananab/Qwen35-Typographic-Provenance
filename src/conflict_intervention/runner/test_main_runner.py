import hashlib,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import bridge_core as core
import main_runner as runner

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Pool:
 def __init__(self,*a,**kw):pass
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def map(self,fn,jobs):
  if fn is runner.render_bridge.render:return ({'source_group_id':g['source_group_id'],'view':v,'image':None,'pixel_sha256':'p'} for g,v in jobs)
  return (None for _ in jobs)
class Batch(dict):
 def to(self,*args):return self
class Processor:
 def __call__(self,**kw):return Batch({**{n:torch.arange(4) for n in core.NAMES},'mm_token_type_ids':torch.zeros(4,dtype=torch.int64)})
class Array:
 def __init__(self,shape,dtype):self.shape=shape;self.dtype=np.dtype(dtype)
 def __getitem__(self,index):
  if len(index)==4 and isinstance(index[-1],list):return np.zeros((2,2048),dtype=self.dtype)
  if len(self.shape)==4:return np.zeros(2,dtype=self.dtype)
  return np.zeros(2048,dtype=self.dtype)
class TestMainRunner(unittest.TestCase):
 def test_source_lock_members_cannot_be_unbound(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
   d=Path(td);nat=d/'natural';nat.mkdir();lock=nat/'main-natural-lock.json';lock.write_text('{}')
   names=('main-natural-bits.npy','main-natural-logits.npy','main-batch-records.jsonl');members=[];bounds=[]
   for name in names:
    p=nat/name;p.write_text(name);item={'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)};bounds.append(item);members.append({'path':name,'bytes':item['bytes'],'sha256':item['sha256']})
   candidate=d/'candidate';candidate.write_text('candidate');pair=d/'pair';pair.write_text('pair')
   for p in (candidate,pair):bounds.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
   bitem=next(x for x in bounds if x['path']==str(candidate));pitem=next(x for x in bounds if x['path']==str(pair))
   c={'natural_root':str(nat),'natural_lock_path':str(lock),'candidate_bits_path':str(candidate),'pair_index_path':str(pair),'inputs':bounds}
   base={'files':{'main-candidate-bits.npy':bitem}};numeric={'files':{'pairs/index.json':pitem}}
   runner.verify_source_bindings(c,{'files':members},base,numeric)
   c['inputs']=bounds[:-1]
   with self.assertRaises(ValueError):runner.verify_source_bindings(c,{'files':members},base,numeric)
 def test_self_prewrite_failure_persists_second_batch(self):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
   d=Path(td);schema=json.loads((Path(__file__).parent/'main-schema-draft-v01.json').read_text());schema['arrays']['main-actual-bits.npy']['shape']=[1,4,1,2,10,2048];schema['arrays']['main-final-bits.npy']['shape']=[1,4,1,2,10,2048];schema['arrays']['main-logits.npy']['shape']=[1,4,1,2,10,2];schema['arrays']['main-valid.npy']['shape']=[1,4,1,2,10];sp=d/'schema.json';sp.write_text(json.dumps(schema))
   ids=[str(i) for i in range(600)];groups=[{'source_group_id':str(i),'label':int(i>=300),'cloud_path':'unused'} for i in range(600)];manifest=d/'manifest.json';manifest.write_text(json.dumps({'groups':groups}))
   dummy=d/'dummy';dummy.write_text('{}');natroot=d/'natural';natroot.mkdir();(natroot/'prompt.utf8').write_text('question');(natroot/'template.utf8').write_text('template')
   bref=lambda n:{'path':n,'bytes':(natroot/n).stat().st_size,'sha256':sha(natroot/n)}
   tensors=Processor()();meta,actual,lh,ch=core.input_hashes({k:v.numpy() for k,v in tensors.items()});nb=natroot/'main-batch-records.jsonl'
   with nb.open('w') as f:
    for model in core.MODELS:
     for recipient in ('REAL','FAKE'):
      for bi in range(150):
       group=list(range(4*bi,4*bi+4));f.write(json.dumps({'model_id':model,'recipient_view':recipient,'batch_index':bi,'batch_group_ids':[str(i) for i in group],'original_group_indices':group,'status':'pass','forward_sequence':1,'processor_tensor_metadata':meta,'actual_processor_tensor_metadata':actual,'legacy_processor_inputs_sha256':lh,'canonical_processor_inputs_sha256':ch,'render_pixel_hashes':['p']*4,'prompt_bytes_ref':bref('prompt.utf8'),'template_bytes_ref':bref('template.utf8'),'witness_carrier_ref':None})+'\n')
   nl=d/'natural-lock.json';nl.write_text(json.dumps({'status':'pass','valid_count':12000,'image_forwards_attempted':12000}));natural_hash=sha(nl)
   nl2=d/'numeric.json';nl2.write_text(json.dumps({'status':'pass','phase':'finalpair','candidate_count':192000,'control_count':48000,'coordinates':393216000,'base_lock_sha256':'placeholder','natural_lock_sha256':natural_hash,'virtual_bits_sha256':'synthetic','pair_count':0}));base=d/'base.json';base.write_text(json.dumps({'status':'pass','phase':'base128','candidate_count':192000,'control_count':48000,'counts':{'Q_pass':96000,'Q_other':0,'control_pass':48000,'control_other':0,'random_pass':96000,'random_fail':0,'random_other':0},'natural_lock_sha256':natural_hash}));nr=json.loads(nl2.read_text());nr['base_lock_sha256']=sha(base);nl2.write_text(json.dumps(nr));patchfile=d/'pairs.json';patchfile.write_text('[]')
   config={'status':'prelocked','attempt_id':1,'model_ids':list(core.MODELS),'processor_mm_token_ids':core.MM_TOKEN_IDS,'code_manifest_path':str(dummy),'code_manifest_sha256':sha(dummy),'code_sha256':{},'scientific_files':{},'schema_path':str(sp),'schema_sha256':sha(sp),'inputs':[],'natural_lock_path':str(nl),'natural_lock_sha256':natural_hash,'numerical_result_lock_path':str(nl2),'numerical_result_lock_sha256':sha(nl2),'base128_lock_path':str(base),'base128_lock_sha256':sha(base),'virtual_bits_sha256':'synthetic','input_manifest':str(manifest),'input_manifest_sha256':sha(manifest),'group_ids':ids,'group_labels':[int(i>=300) for i in range(600)],'model_mapping':str(dummy),'model_mapping_sha256':sha(dummy),'environment_manifest_path':str(dummy),'environment_manifest_sha256':sha(dummy),'natural_root':str(natroot),'candidate_bits_path':str(d/'candidate.npy'),'pair_index_path':str(patchfile),'causal_package':'unused','answer_package':'unused','fonts':'unused'}
   cp=d/'config.json';cp.write_text(json.dumps(config));release=d/'release.json';release.write_text(json.dumps({'status':'approved_cloud_native_main','preexecution_sha256':sha(cp)}))
   natural=Array((10,600,2,3,2048),'<u2');logits=Array((10,600,2,2),'<f4');parent=Array((10,600,2,2,2,2,2,2048),'<u2');real_load=np.load
   def load(path,*a,**kw):
    if str(path)==str(natroot/'main-natural-bits.npy'):return natural
    if str(path)==str(natroot/'main-natural-logits.npy'):return logits
    if str(path)==str(d/'candidate.npy'):return parent
    return real_load(path,*a,**kw)
   condition={'kind':'self','dose':None,'sign':None};jobs=[(0,'A0',0,condition,0,'REAL',0,0,'L8'),(0,'A0',0,condition,0,'REAL',0,1,'L16')]
   hooks={'hook_calls':{'L8':1,'L16':1,'final':1},'last_positions':[0]*4,'physical_last_position':0};states=torch.zeros((4,3,2048),dtype=torch.bfloat16);scores=torch.zeros((4,2));forwards=[(scores,states,torch.zeros((4,2048),dtype=torch.bfloat16),hooks),(scores,states,torch.ones((4,2048),dtype=torch.bfloat16),hooks)]
   with patch.object(runner.main_inputs,'verify_virtual'),patch.object(runner,'verify_external_bindings'),patch.object(runner,'verify_source_bindings'),patch.object(runner.np,'load',side_effect=load),patch.object(runner,'check_environment'),patch.object(runner.concurrent.futures,'ProcessPoolExecutor',Pool),patch.object(runner,'load_model',return_value=(object(),Processor(),'template','question')),patch.object(runner.main_schedule,'jobs',return_value=iter(jobs)),patch.object(runner.capture,'forward',side_effect=forwards),patch.object(torch.Tensor,'to',lambda self,*a,**kw:self),patch.object(runner.torch.cuda,'synchronize'),patch.object(runner.torch.cuda,'reset_peak_memory_stats'),patch.object(runner.torch.cuda,'max_memory_allocated',return_value=0),patch.object(runner.torch.cuda,'max_memory_reserved',return_value=0):
    status=runner.run(cp,release,d/'out')
   self.assertEqual(status,'gate_failed');lock=json.loads((d/'out/main-result-lock.json').read_text());self.assertEqual((lock['image_forwards_attempted'],lock['valid_count'],lock['stop_reason']),(8,8,'prewrite_mismatch'))
   rows=[json.loads(x) for x in (d/'out/main-rows.jsonl').read_text().splitlines()];self.assertEqual(len(rows),8);self.assertTrue(all(x['prewrite_matches_natural'] for x in rows[:4]));self.assertTrue(all(not x['prewrite_matches_natural'] for x in rows[4:]));self.assertTrue(set(schema['files']['main-rows.jsonl']['required_fields'])<=rows[0].keys())
if __name__=='__main__':unittest.main()
