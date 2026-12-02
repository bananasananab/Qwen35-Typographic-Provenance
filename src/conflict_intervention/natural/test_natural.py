import hashlib,itertools,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
import bridge_core as core
import natural_runner as runner

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
class Pool:
 def __init__(self,*a,**kw):pass
 def __enter__(self):return self
 def __exit__(self,*a):pass
 def map(self,fn,jobs):
  if fn is runner.render_bridge.render:return ({'source_group_id':g['source_group_id'],'view':v,'image':None,'pixel_sha256':'pix','text':'Answer: '+v,'seed':20261111,'metadata':{}} for g,v in jobs)
  return (None for _ in jobs)
class Batch(dict):
 def to(self,*args):return self
class Processor:
 def __call__(self,**kw):
  return Batch({'input_ids':torch.tensor([[1,2,3]]*4),'attention_mask':torch.ones((4,3),dtype=torch.int64),'image_grid_thw':torch.ones((4,3),dtype=torch.int64),'pixel_values':torch.ones((4,2),dtype=torch.float32),'mm_token_type_ids':torch.zeros((4,3),dtype=torch.int64)})
class TestNatural(unittest.TestCase):
 def test_schedule(self):
  jobs=list(runner.jobs());self.assertEqual(len(jobs),3000);self.assertEqual(len(set(jobs)),3000);self.assertEqual(jobs[0],(0,'A0',0,'REAL',0));self.assertEqual(jobs[-1][4],149)
 def test_first_success_and_second_forward_failure(self): self.exercise(False)
 def test_full_synthetic_coverage(self): self.exercise(True)
 def exercise(self,full):
  with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as td:
   d=Path(td);sp=Path(__file__).parent/'natural-schema-draft-v03.json';dummy=d/'dummy';dummy.write_text('x')
   groups=[{'original_group_index':i,'source_group_id':str(i),'label':int(i>=300),'cloud_path':str(d/f'images/{i}.png'),'bytes':1,'sha256':'x'} for i in range(600)]
   original=[{'source_group_id':str(i),'label':int(i>=300),'image_path':f'images/{i}.png','processed_sha256':'x'} for i in range(600)]
   oldmanifest=d/'old-manifest.jsonl';oldmanifest.write_text(''.join(json.dumps(x)+'\n' for x in original))
   tensors=Processor()();arrays={k:v.numpy() for k,v in tensors.items()};legacy,actual,legacy_hash,_=core.input_hashes(arrays)
   batches=d/'old-batches.jsonl'
   with batches.open('w') as f:
    seq=0
    for mi,model,ri,recipient,bi in runner.jobs():
     seq+=1;ids=[str(i) for i in range(4*bi,4*bi+4)]
     f.write(json.dumps({'model_id':model,'recipient_view':recipient,'batch_index':bi,'forward_sequence':seq,'batch_group_ids':ids,'render_pixel_hashes':['pix']*4,'processor_tensor_metadata':legacy,'processor_inputs_hash':legacy_hash})+'\n')
   templates=d/'old-templates.jsonl';templates.write_text(''.join(json.dumps({'model_id':x,'text':'prompt'})+'\n' for x in core.MODELS))
   files=[{'name':n,'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for n,p in [('manifest',oldmanifest),('old_batches',batches),('old_templates',templates)]]
   manifest=d/'inputs.json';manifest.write_text(json.dumps({'groups':groups,'files':files}))
   mapping_entries=[{'original':'./models/Qwen3.5-2B/'+str(i),'cloud':str(d/str(i)),'expected_bytes':1,'expected_sha256':'x'} for i in range(13)]
   adapters={}
   for model in core.MODELS[1:]:
    arm,seed=model.split('-');adapters[model]=str(d/(model+'.pt'));mapping_entries.append({'original':f'runs/adapters/adapter-single-{arm.lower()}-{seed}-v01.pt','cloud':adapters[model],'expected_bytes':1,'expected_sha256':'x'})
   mapping=d/'mapping.json';mapping.write_text(json.dumps({'entries':mapping_entries}))
   env=d/'environment.json';env.write_text(json.dumps({'python_executable':__import__('sys').executable,'files':[{'path':str(dummy),'bytes':1,'sha256':sha(dummy)}]}))
   c={'code_manifest_path':str(dummy),'code_manifest_sha256':sha(dummy),'model_ids':list(core.MODELS),'group_ids':[str(i) for i in range(600)],'group_labels':[int(i>=300) for i in range(600)],'status':'prelocked','processor_mm_token_ids':core.MM_TOKEN_IDS,'attempt_id':1,'code_sha256':{},'scientific_files':{},'schema_path':str(sp),'schema_sha256':sha(sp),'input_manifest':str(manifest),'input_manifest_sha256':sha(manifest),'old_manifest':str(oldmanifest),'image_root':str(d),'old_batch_records':str(batches),'old_batch_records_sha256':sha(batches),'old_templates':str(templates),'model_mapping':str(mapping),'model_mapping_sha256':sha(mapping),'model_path':str(d),'adapters':adapters,'environment_manifest_path':str(env),'environment_manifest_sha256':sha(env),'processor_code_path':str(dummy),'processor_code_sha256':sha(dummy),'causal_package':'unused','answer_package':'unused','fonts':'unused'}
   cp=d/'config.json';cp.write_text(json.dumps(c));release=d/'release.json';release.write_text(json.dumps({'status':'approved_cloud_native_natural','preexecution_sha256':sha(cp)}))
   hook={'hook_calls':{'L8':1,'L16':1,'final':1},'last_positions':[2]*4,'physical_last_position':2};first=(torch.zeros((4,2)),torch.zeros((4,3,2048),dtype=torch.bfloat16),None,hook)
   fake_jobs=list(runner.jobs()) if full else [(0,'A0',0,'REAL',0),(0,'A0',0,'REAL',1)]
   forwards=itertools.repeat(first,3000) if full else [first,RuntimeError('synthetic')]
   with patch.object(runner,'check_environment'),patch.object(runner.concurrent.futures,'ProcessPoolExecutor',Pool),patch.object(runner,'load_model',return_value=(object(),Processor(),'prompt','question')),patch.object(runner,'jobs',return_value=iter(fake_jobs)),patch.object(runner.capture,'forward',side_effect=forwards),patch.object(runner.torch.cuda,'empty_cache'),patch.object(runner.torch.cuda,'synchronize'),patch.object(runner.torch.cuda,'reset_peak_memory_stats'),patch.object(runner.torch.cuda,'max_memory_allocated',return_value=0),patch.object(runner.torch.cuda,'max_memory_reserved',return_value=0):
    status=runner.run(cp,release,d/'out')
   self.assertEqual(status,'pass' if full else 'forward_failed');lock=json.loads((d/'out/main-natural-lock.json').read_text());self.assertEqual((lock['image_forwards_attempted'],lock['valid_count']),(12000,12000) if full else (8,4))
   rows=[json.loads(x) for x in (d/'out/main-condition-rows.jsonl').read_text().splitlines()];records=[json.loads(x) for x in (d/'out/main-batch-records.jsonl').read_text().splitlines()]
   self.assertEqual(len(rows),12000 if full else 4);self.assertEqual(len(records),3000 if full else 2);self.assertTrue(all(x['status']=='pass' for x in records) if full else [x['status'] for x in records]==['pass','forward_failed']);times=[json.loads(x) for x in (d/'out/main-timing.jsonl').read_text().splitlines()];self.assertEqual(len(times),3000 if full else 1)
   if full:self.assertIsInstance(times[0]['model_load_elapsed_ns'],int);self.assertEqual(times[1]['model_load_elapsed_ns'],0)
   ledger=[json.loads(x) for x in (d/'out/main-forward-ledger.jsonl').read_text().splitlines()];self.assertEqual(ledger[1]['batch_execution_id'],records[0]['batch_execution_id']);self.assertLessEqual(ledger[1]['timestamp_monotonic_ns'],records[0]['forward_started_monotonic_ns'])
   self.assertEqual(set(rows[0]['actual_processor_tensor_metadata']),set(core.ACTUAL_NAMES));self.assertEqual(set(rows[0]['processor_tensor_metadata']),set(core.NAMES))
   self.assertEqual(len(list((d/'out').glob('witness-*.npz'))),40 if full else 1);side=json.loads(next((d/'out').glob('witness-*.json')).read_text());self.assertNotIn('model_id',side);self.assertEqual(set(side['tensors']),set(core.ACTUAL_NAMES))
   schema=json.loads(sp.read_text());self.assertTrue(set(schema['files']['main-condition-rows.jsonl']['required_fields'])<=rows[0].keys());self.assertTrue(set(schema['files']['main-batch-records.jsonl']['required_fields'])<=records[0].keys())
   self.assertEqual(rows[0]['natural_bits_ref'],{'file':'main-natural-bits.npy','index':[0,0,0]});self.assertEqual(len(lock['files']),len({x['path'] for x in lock['files']}));self.assertTrue({'main-natural-bits.npy','main-natural-logits.npy','main-natural-valid.npy','main-timing.jsonl'}<={x['path'] for x in lock['files']})
if __name__=='__main__':unittest.main()
