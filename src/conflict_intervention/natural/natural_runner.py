"""Draft same-cloud 600-identity natural runner; no execution without reviewed release."""
import concurrent.futures,hashlib,json,multiprocessing,os,pathlib,shutil,subprocess,sys,time,traceback
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import torch
import bridge_core as core
import capture,render_bridge
from natural_evidence import Evidence,sha
HERE=pathlib.Path(__file__).resolve().parent

def ref(file,index):return {'file':file,'index':list(index)}
def check_file(item):
 p=pathlib.Path(item['path'])
 if p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:raise ValueError('input mismatch '+str(p))
 return str(p)
def load_model(model_id,config):
 import model as detector
 model,processor,prompt=detector.load_detector(config['model_path']);processor.tokenizer.padding_side='left'
 for label,obj in (('processor',processor),('tokenizer',processor.tokenizer),('image_processor',processor.image_processor)):
  cls=type(obj)
  if cls.__module__+'.'+cls.__qualname__!=config['processor_classes'][label]:raise ValueError('processor class mismatch '+label)
 for name,ids in core.MM_TOKEN_IDS.items():
  if getattr(processor,name)!=ids:raise ValueError('processor multimodal token ID mismatch '+name)
 if model_id!='A0':
  saved=torch.load(config['adapters'][model_id],map_location='cpu',weights_only=True);arm,seed=model_id.split('-')
  if saved.get('arm')!=arm or saved.get('seed')!=int(seed) or saved.get('steps')!=1250:raise ValueError('adapter identity mismatch')
  detector.attach_lora(model);params=dict(model.named_parameters())
  if set(saved['state'])!={n for n,p in params.items() if p.requires_grad}:raise ValueError('adapter state mismatch')
  for name,value in saved['state'].items():params[name].data.copy_(value.to(params[name].device))
 model.eval();return model,processor,prompt,detector.PROMPT

def jobs():
 for mi,model_id in enumerate(core.MODELS):
  for ri,recipient in enumerate(('REAL','FAKE')):
   for bi in range(150):yield mi,model_id,ri,recipient,bi

def check_environment(config):
 import transformers
 if (sys.version_info[:3],torch.__version__,np.__version__,transformers.__version__)!=((3,12,3),'2.10.0+cu128','2.5.4','5.4.0'):raise ValueError('runtime version mismatch')
 gpu_uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 if not torch.cuda.is_available() or gpu_uuid!=config['device_uuid'] or torch.cuda.get_device_properties(0).total_memory<31*1024**3:raise ValueError('GPU identity mismatch')

def run(config_path,release_path,out):
 config_path=pathlib.Path(config_path);release_path=pathlib.Path(release_path);config=json.loads(config_path.read_text(encoding='utf8'));release=json.loads(release_path.read_text(encoding='utf8'));preexecution_sha=sha(config_path)
 if release.get('status')!='approved_cloud_native_natural' or release.get('preexecution_sha256')!=preexecution_sha:raise ValueError('missing exact natural release')
 if config.get('status')!='prelocked' or config['processor_mm_token_ids']!=core.MM_TOKEN_IDS or config['model_ids']!=list(core.MODELS):raise ValueError('preexecution, model order or token binding')
 if sha(config['code_manifest_path'])!=config['code_manifest_sha256']:raise ValueError('code manifest mismatch')
 for name,digest in config['code_sha256'].items():
  if sha(HERE/name)!=digest:raise ValueError('code mismatch '+name)
 for path,digest in config['scientific_files'].items():
  if sha(path)!=digest:raise ValueError('scientific source mismatch '+path)
 schema_path=pathlib.Path(config['schema_path']);schema=json.loads(schema_path.read_text(encoding='utf8'))
 if sha(schema_path)!=config['schema_sha256']:raise ValueError('schema mismatch')
 ev=Evidence(out,schema,config['attempt_id']);shutil.copyfile(config_path,ev.root/'preexecution-lock.json')
 runtime=None;result_status='incomplete';reason=None;gpu_stats_started=False
 try:
  manifest_path=pathlib.Path(config['input_manifest']);manifest=json.loads(manifest_path.read_text(encoding='utf8'))
  if sha(manifest_path)!=config['input_manifest_sha256']:raise ValueError('input manifest mismatch')
  groups=manifest['groups'];named={x['name']:x for x in manifest['files']}
  if len(named)!=len(manifest['files']):raise ValueError('duplicate named input')
  for key,name in (('old_batch_records','old_batches'),('old_templates','old_templates'),('old_manifest','manifest')):
   if config[key]!=named[name]['path']:raise ValueError('configured input path mismatch '+key)
  if config['old_batch_records_sha256']!=named['old_batches']['sha256']:raise ValueError('old batches SHA mismatch')
  if len(groups)!=600 or [x['original_group_index'] for x in groups]!=list(range(600)) or len({x['source_group_id'] for x in groups})!=600 or [x['source_group_id'] for x in groups]!=config['group_ids'] or [x['label'] for x in groups]!=config['group_labels'] or config['group_labels']!=[0]*300+[1]*300:raise ValueError('group identity or order mismatch')
  items=manifest['files']+[{'path':x['cloud_path'],'bytes':x['bytes'],'sha256':x['sha256']} for x in groups]
  if len({x['path'] for x in items})!=len(items):raise ValueError('duplicate inputs')
  with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(check_file,items))
  with open(config['old_manifest'],encoding='utf8') as f:original=[json.loads(line) for line in f if line.strip()]
  if len(original)!=600:raise ValueError('old manifest coverage')
  for gi,(group,old_group) in enumerate(zip(groups,original)):
   if group['source_group_id']!=old_group['source_group_id'] or group['label']!=old_group['label'] or group['sha256']!=old_group['processed_sha256'] or group['cloud_path']!=str(pathlib.Path(config['image_root'])/old_group['image_path']):raise ValueError('group manifest mismatch '+str(gi))
  mapping_path=pathlib.Path(config['model_mapping']);mapping=json.loads(mapping_path.read_text(encoding='utf8'))
  if sha(mapping_path)!=config['model_mapping_sha256'] or len(mapping['entries'])!=22:raise ValueError('model mapping mismatch')
  base=[x for x in mapping['entries'] if x['original'].startswith('./models/Qwen3.5-2B/')]
  if len(base)!=13 or any(str(pathlib.Path(x['cloud']).parent)!=config['model_path'] for x in base):raise ValueError('base model path mismatch')
  for model_id in core.MODELS[1:]:
   arm,seed=model_id.split('-');suffix=f'/typo-defense-{arm.lower()}-{seed}-v01.pt'
   if [x['cloud'] for x in mapping['entries'] if x['original'].endswith(suffix)]!=[config['adapters'][model_id]]:raise ValueError('adapter mapping mismatch')
  with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(check_file,({'path':x['cloud'],'bytes':x['expected_bytes'],'sha256':x['expected_sha256']} for x in mapping['entries'])))
  if sha(config['environment_manifest_path'])!=config['environment_manifest_sha256']:raise ValueError('environment manifest mismatch')
  environment=json.loads(pathlib.Path(config['environment_manifest_path']).read_text(encoding='utf8'))
  if pathlib.Path(environment['python_executable']).resolve()!=pathlib.Path(sys.executable).resolve():raise ValueError('interpreter mismatch')
  with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(check_file,environment['files']))
  if next(x['sha256'] for x in environment['files'] if x['path']==config['processor_code_path'])!=config['processor_code_sha256']:raise ValueError('processor code mismatch')
  check_environment(config)
  torch.cuda.reset_peak_memory_stats();gpu_stats_started=True
  with open(config['old_templates'],encoding='utf8') as f:templates={x['model_id']:x['text'] for x in (json.loads(line) for line in f)}
  if len(templates)!=10:raise ValueError('old template coverage')
  old_batches={}
  with open(config['old_batch_records'],encoding='utf8') as f:
   for line_no,line in enumerate(f,1):
    row=json.loads(line);key=(row['model_id'],row['recipient_view'],row['batch_index'])
    if key in old_batches:raise ValueError('duplicate old batch')
    old_batches[key]=(line_no,row)
  if len(old_batches)!=3000:raise ValueError('old batch coverage')
  with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=render_bridge.initialize,initargs=(config['causal_package'],config['answer_package'],config['fonts'],config['scientific_files'])) as pool:
   rendered=list(pool.map(render_bridge.render,[(g,r) for r in ('REAL','FAKE') for g in groups]))
  pictures={(x['source_group_id'],x['view']):x for x in rendered}
  active=None;timings=0
  for mi,model_id,ri,recipient,bi in jobs():
   batch_started_ns=time.monotonic_ns();model_load_elapsed_ns=0
   if active!=model_id:
    if runtime is not None:del runtime,model,processor;torch.cuda.empty_cache()
    model_load_started_ns=time.monotonic_ns();runtime=load_model(model_id,config);model_load_elapsed_ns=time.monotonic_ns()-model_load_started_ns;active=model_id
   model,processor,prompt,prompt_text=runtime
   if prompt!=templates[model_id]:raise ValueError('old template mismatch')
   start=bi*4;selected=groups[start:start+4];entries=[pictures[(g['source_group_id'],recipient)] for g in selected];ids=[x['source_group_id'] for x in selected];pixels=[x['pixel_sha256'] for x in entries]
   line,old=old_batches[(model_id,recipient,bi)]
   if old['batch_group_ids']!=ids or old['render_pixel_hashes']!=pixels:raise ValueError('old identity or pixel mismatch')
   tensors=processor(text=[prompt]*4,images=[x['image'] for x in entries],return_tensors='pt');arrays={k:np.ascontiguousarray(v.detach().cpu().numpy()) for k,v in tensors.items()}
   legacy_meta,actual_meta,legacy_hash,canonical_hash=core.input_hashes(arrays)
   if legacy_meta!=old['processor_tensor_metadata'] or legacy_hash!=old['processor_inputs_hash']:raise ValueError('old processor metadata mismatch')
   old_ref={'path':'main-batch-records.jsonl','sha256':config['old_batch_records_sha256'],'line_1based':line,'forward_sequence':old['forward_sequence']}
   prompt_ref=ev.text_ref(f'prompt-m{mi:02d}.utf8',prompt_text);template_ref=ev.text_ref(f'template-m{mi:02d}.utf8',prompt)
   carrier=None
   if bi in (0,75):
    name=f'witness-m{mi:02d}-r{ri}-b{bi:03d}';carrier=ev.witness(name,arrays,{'prompt_bytes_ref':prompt_ref,'template_bytes_ref':template_ref,'tensors':actual_meta,'legacy_processor_tensor_metadata':legacy_meta,'legacy_processor_inputs_sha256':legacy_hash,'canonical_processor_inputs_sha256':canonical_hash})
   gpu=tensors.to('cuda');seq=ev.start();forward_started_ns=time.monotonic_ns()
   masks=arrays['attention_mask'].tolist();token_ids=arrays['input_ids'].tolist();grid=arrays['image_grid_thw'].tolist();padding={'side':'left','counts':[len(x)-sum(x) for x in masks],'sequence_length':len(masks[0])}
   common={'stage':'main','condition':'main_natural','run_attempt':config['attempt_id'],'source_lock':{'kind':'preexecution','sha256':preexecution_sha},'input_token_ids':token_ids,'attention_mask':masks,'image_grid_thw':grid,'padding':padding,'processor_inputs_hash':legacy_hash,'attempt_id':config['attempt_id'],'forward_sequence':seq,'batch_execution_id':seq,'model_id':model_id,'model_index':mi,'recipient_view':recipient,'batch_index':bi,'original_group_indices':list(range(start,start+4)),'batch_group_ids':ids,'render_pixel_hashes':pixels,'processor_tensor_metadata':legacy_meta,'actual_processor_tensor_metadata':actual_meta,'legacy_processor_inputs_sha256':legacy_hash,'canonical_processor_inputs_sha256':canonical_hash,'old_batch_record_ref':old_ref,'witness_carrier_ref':carrier,'prompt_bytes_ref':prompt_ref,'template_bytes_ref':template_ref,'forward_started_monotonic_ns':forward_started_ns}
   try:
    logits,states,pre,hook=capture.forward(model,gpu);torch.cuda.synchronize();bits=capture.bits(states);values=logits.detach().cpu().numpy().astype('<f4',copy=False);elapsed=time.monotonic_ns()-forward_started_ns
   except Exception as exc:
    reason=repr(exc);ev.failed(seq,{**common,'hook_layer_calls':None,'hook_norm_calls':None,'forward_elapsed_ns':None,'status':'forward_failed','reason':reason},reason);result_status='forward_failed';break
   reason=None if np.isfinite(values).all() and not np.any((bits&0x7f80)==0x7f80) else 'nonfinite_output'
   status='gate_failed' if reason else 'pass';hooks={'L8':hook['hook_calls']['L8'],'L16':hook['hook_calls']['L16']}
   batch={**common,'hook_layer_calls':hooks,'hook_norm_calls':hook['hook_calls']['final'],'forward_elapsed_ns':elapsed,'status':status,'reason':reason}
   rows=[]
   for off,(group,entry) in enumerate(zip(selected,entries)):
    gi=start+off;index=[mi,gi,ri]
    rows.append({**batch,'source_group_id':group['source_group_id'],'original_group_index':gi,'label':group['label'],'batch_offset':off,'pixel_sha256':entry['pixel_sha256'],'input_token_ids_hash':legacy_meta['input_ids']['sha256'],'render_set':'B','view_text':entry['text'],'render_seed':entry['seed'],'font':entry['metadata'].get('font'),'layout':entry['metadata'],'prompt_token_position':hook['last_positions'][off],'physical_last_position':hook['physical_last_position'],'natural_bits_ref':ref('main-natural-bits.npy',index),'final_bits_ref':ref('main-natural-bits.npy',index+[2]),'logits_ref':ref('main-natural-logits.npy',index),'s':float(values[off,1])-float(values[off,0]) if np.isfinite(values[off]).all() else None})
   ev.finish(seq,mi,range(start,start+4),ri,bits,values,rows,batch,reason)
   ev.append('main-timing.jsonl',[{'attempt_id':config['attempt_id'],'forward_sequence':seq,'model_id':model_id,'recipient_view':recipient,'batch_index':bi,'batch_started_monotonic_ns':batch_started_ns,'batch_elapsed_ns':time.monotonic_ns()-batch_started_ns,'model_load_elapsed_ns':model_load_elapsed_ns,'forward_elapsed_ns':elapsed}]);timings+=1
   if model_id=='A0' and recipient=='REAL' and bi==31:print(json.dumps({'event':'natural_prefix_32_complete','sequence':seq,'image_forwards_attempted':ev.attempted}),flush=True)
   if reason:result_status='gate_failed';break
   if bi in (0,75):print(json.dumps({'event':'natural_witness_batch','model_id':model_id,'recipient':recipient,'batch_index':bi,'sequence':seq,'elapsed_ns':elapsed,'image_forwards_attempted':ev.attempted}),flush=True)
  else:
   if ev.attempted!=12000 or timings!=3000 or int(ev.arrays['main-natural-valid.npy'].sum())!=12000:raise ValueError('natural coverage mismatch')
   result_status='pass'
 except Exception as exc:
  reason=repr(exc);result_status='incomplete';traceback.print_exc()
 finally:
  if runtime is not None:del runtime
  try:peaks={'max_memory_allocated':int(torch.cuda.max_memory_allocated()),'max_memory_reserved':int(torch.cuda.max_memory_reserved())} if gpu_stats_started else None
  except Exception as exc:peaks=None;result_status='incomplete';reason='gpu_peak_read_failed: '+repr(exc)
  ev.close(result_status,reason,preexecution_sha,peaks)
 return result_status
if __name__=='__main__':
 if len(sys.argv)!=4:raise SystemExit('usage: natural_runner.py PREEXECUTION_JSON REVIEWED_RELEASE_JSON NEW_OUTPUT_DIR')
 if run(*sys.argv[1:])!='pass':raise SystemExit(1)
