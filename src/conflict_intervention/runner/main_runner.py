"""Draft same-cloud 240000-intervention runner; blocked without reviewed release."""
import concurrent.futures,hashlib,json,multiprocessing,os,pathlib,shutil,subprocess,sys,time,traceback
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import numpy as np
import torch
import bridge_core as core
import capture,render_bridge,main_schedule,main_inputs
from main_evidence import Evidence,sha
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

def check_environment(config):
 import transformers
 if (sys.version_info[:3],torch.__version__,np.__version__,transformers.__version__)!=((3,12,3),'2.10.0+cu128','2.5.4','5.4.0'):raise ValueError('runtime version mismatch')
 uuid=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip()
 if not torch.cuda.is_available() or uuid!=config['device_uuid'] or torch.cuda.get_device_properties(0).total_memory<31*1024**3:raise ValueError('GPU identity mismatch')

def verify_external_bindings(config,manifest,mapping,environment):
 bounds={str(pathlib.Path(x['path']).resolve()):(x['bytes'],x['sha256']) for x in config['inputs']}
 if len(bounds)!=len(config['inputs']):raise ValueError('duplicate input paths')
 for group in manifest['groups']:
  if bounds.get(str(pathlib.Path(group['cloud_path']).resolve()))!=(group['bytes'],group['sha256']):raise ValueError('image not bound')
 if len(mapping['entries'])!=22:raise ValueError('model mapping coverage')
 base=[x for x in mapping['entries'] if x['original'].startswith('./models/Qwen3.5-2B/')]
 if len(base)!=13 or any(str(pathlib.Path(x['cloud']).parent)!=config['model_path'] for x in base):raise ValueError('model path mismatch')
 for model_id in core.MODELS[1:]:
  arm,seed=model_id.split('-');suffix=f'/typo-defense-{arm.lower()}-{seed}-v01.pt'
  if [x['cloud'] for x in mapping['entries'] if x['original'].endswith(suffix)]!=[config['adapters'][model_id]]:raise ValueError('adapter mapping mismatch')
 for x in mapping['entries']:
  if bounds.get(str(pathlib.Path(x['cloud']).resolve()))!=(x['expected_bytes'],x['expected_sha256']):raise ValueError('model file not bound')
 if pathlib.Path(environment['python_executable']).resolve()!=pathlib.Path(sys.executable).resolve():raise ValueError('interpreter mismatch')
 for x in environment['files']:
  if bounds.get(str(pathlib.Path(x['path']).resolve()))!=(x['bytes'],x['sha256']):raise ValueError('environment file not bound')
 for path,digest in config['scientific_files'].items():
  if str(pathlib.Path(path).resolve()) not in bounds or bounds[str(pathlib.Path(path).resolve())][1]!=digest:raise ValueError('scientific source not bound')

def verify_source_bindings(config,natural_lock,base,numeric):
 natural_root=pathlib.Path(config['natural_root']).resolve()
 if pathlib.Path(config['natural_lock_path']).resolve().parent!=natural_root:raise ValueError('natural lock root mismatch')
 bounds={str(pathlib.Path(x['path']).resolve()):(x['bytes'],x['sha256']) for x in config['inputs']}
 if len(bounds)!=len(config['inputs']):raise ValueError('duplicate input paths')
 natural_members={x['path'] for x in natural_lock['files']}
 if not {'main-natural-bits.npy','main-natural-logits.npy','main-batch-records.jsonl'}<=natural_members:raise ValueError('natural lock required members missing')
 for item in natural_lock['files']:
  path=natural_root/item['path']
  if not path.resolve().is_relative_to(natural_root) or bounds.get(str(path.resolve()))!=(item['bytes'],item['sha256']):raise ValueError('natural lock member not bound '+str(path))
 for lock in (base,numeric):
  for item in lock['files'].values():
   path=pathlib.Path(item['path']).resolve()
   if bounds.get(str(path))!=(item['bytes'],item['sha256']):raise ValueError('numerical lock member not bound '+str(path))
 if pathlib.Path(base['files']['main-candidate-bits.npy']['path']).resolve()!=pathlib.Path(config['candidate_bits_path']).resolve():raise ValueError('new candidate path mismatch')
 if pathlib.Path(numeric['files']['pairs/index.json']['path']).resolve()!=pathlib.Path(config['pair_index_path']).resolve():raise ValueError('new pair index path mismatch')

def run(config_path,release_path,out):
 config_path=pathlib.Path(config_path);release_path=pathlib.Path(release_path);config=json.loads(config_path.read_text(encoding='utf8'));release=json.loads(release_path.read_text(encoding='utf8'));pre_sha=sha(config_path)
 if release.get('status')!='approved_cloud_native_main' or release.get('preexecution_sha256')!=pre_sha:raise ValueError('missing exact reviewed main release')
 if config.get('status')!='prelocked' or config['model_ids']!=list(core.MODELS) or config['processor_mm_token_ids']!=core.MM_TOKEN_IDS:raise ValueError('preexecution model/token binding')
 for name,digest in config['code_sha256'].items():
  if sha(HERE/name)!=digest:raise ValueError('code mismatch '+name)
 if sha(config['code_manifest_path'])!=config['code_manifest_sha256']:raise ValueError('code manifest mismatch')
 for path,digest in config['scientific_files'].items():
  if sha(path)!=digest:raise ValueError('scientific source mismatch '+path)
 schema_path=pathlib.Path(config['schema_path']);schema=json.loads(schema_path.read_text(encoding='utf8'))
 if sha(schema_path)!=config['schema_sha256'] or schema['axes']['condition']!=list(main_schedule.CONDITIONS):raise ValueError('schema or condition mismatch')
 ev=Evidence(out,schema,config['attempt_id']);shutil.copyfile(config_path,ev.root/'preexecution-lock.json')
 runtime=None;status='incomplete';reason=None;gpu_stats_started=False
 try:
  with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:list(pool.map(check_file,config['inputs']))
  if sha(config['natural_lock_path'])!=config['natural_lock_sha256'] or sha(config['numerical_result_lock_path'])!=config['numerical_result_lock_sha256'] or sha(config['base128_lock_path'])!=config['base128_lock_sha256']:raise ValueError('stage source lock mismatch')
  natural_lock=json.loads(pathlib.Path(config['natural_lock_path']).read_text(encoding='utf8'));numeric=json.loads(pathlib.Path(config['numerical_result_lock_path']).read_text(encoding='utf8'));base=json.loads(pathlib.Path(config['base128_lock_path']).read_text(encoding='utf8'))
  if natural_lock['status']!='pass' or natural_lock['valid_count']!=12000 or natural_lock['image_forwards_attempted']!=12000:raise ValueError('natural not admitted')
  if numeric['status']!='pass' or numeric['phase']!='finalpair' or numeric['candidate_count']!=192000 or numeric['control_count']!=48000 or numeric['coordinates']!=393216000 or numeric['base_lock_sha256']!=config['base128_lock_sha256'] or numeric['natural_lock_sha256']!=config['natural_lock_sha256'] or numeric['virtual_bits_sha256']!=config['virtual_bits_sha256']:raise ValueError('new numerical result not admitted')
  if base['status'] not in ('pass','eligible_for_pair') or base['phase']!='base128' or base['candidate_count']!=192000 or base['control_count']!=48000 or base['natural_lock_sha256']!=config['natural_lock_sha256']:raise ValueError('new base not linked to natural')
  counts=base['counts']
  if counts['Q_pass']!=96000 or counts['Q_other']!=0 or counts['control_pass']!=48000 or counts['control_other']!=0 or counts['random_other']!=0 or counts['random_pass']+counts['random_fail']!=96000 or numeric['pair_count']!=counts['random_fail']:raise ValueError('numerical eligibility coverage mismatch')
  verify_source_bindings(config,natural_lock,base,numeric)
  manifest=json.loads(pathlib.Path(config['input_manifest']).read_text(encoding='utf8'))
  if sha(config['input_manifest'])!=config['input_manifest_sha256']:raise ValueError('input manifest mismatch')
  groups=manifest['groups']
  if len(groups)!=600 or [x['source_group_id'] for x in groups]!=config['group_ids'] or [x['label'] for x in groups]!=config['group_labels'] or config['group_labels']!=[0]*300+[1]*300:raise ValueError('group identity mismatch')
  if sha(config['model_mapping'])!=config['model_mapping_sha256'] or sha(config['environment_manifest_path'])!=config['environment_manifest_sha256']:raise ValueError('environment/model mapping mismatch')
  mapping=json.loads(pathlib.Path(config['model_mapping']).read_text(encoding='utf8'));environment=json.loads(pathlib.Path(config['environment_manifest_path']).read_text(encoding='utf8'))
  verify_external_bindings(config,manifest,mapping,environment)
  check_environment(config);torch.cuda.reset_peak_memory_stats();gpu_stats_started=True
  natroot=pathlib.Path(config['natural_root']);natural=np.load(natroot/'main-natural-bits.npy',mmap_mode='r');natural_logits=np.load(natroot/'main-natural-logits.npy',mmap_mode='r');parent=np.load(config['candidate_bits_path'],mmap_mode='r')
  if natural.shape!=(10,600,2,3,2048) or natural.dtype.str!='<u2' or natural_logits.shape!=(10,600,2,2) or natural_logits.dtype.str!='<f4' or parent.shape!=(10,600,2,2,2,2,2,2048) or parent.dtype.str!='<u2':raise ValueError('source array dtype/shape mismatch')
  patches=json.loads(pathlib.Path(config['pair_index_path']).read_text(encoding='utf8'))
  if len(patches)!=numeric['pair_count'] or any(x['termination']!='pass' or x['patch'] is None or x['index'][-1]!=1 for x in patches):raise ValueError('new pair result incomplete or not passed')
  main_inputs.verify_virtual(parent,patches,pathlib.Path(config['numerical_result_lock_path']).parent,config['virtual_bits_sha256'])
  batchfile=natroot/'main-batch-records.jsonl';batch_sha=sha(batchfile);old_batches={}
  with batchfile.open(encoding='utf8') as f:
   for line_no,line in enumerate(f,1):
    r=json.loads(line);key=(r['model_id'],r['recipient_view'],r['batch_index'])
    if key in old_batches or r['status']!='pass':raise ValueError('natural batch duplicate/failure')
    old_batches[key]=(line_no,r)
  if len(old_batches)!=3000:raise ValueError('natural batch coverage mismatch')
  with concurrent.futures.ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=render_bridge.initialize,initargs=(config['causal_package'],config['answer_package'],config['fonts'],config['scientific_files'])) as pool:
   rendered=list(pool.map(render_bridge.render,[(g,r) for r in ('REAL','FAKE') for g in groups]))
  pictures={(x['source_group_id'],x['view']):x for x in rendered};active=None;timings=0
  for mi,model_id,ci,condition,ri,recipient,bi,li,layer in main_schedule.jobs():
   batch_started_ns=time.monotonic_ns();model_load_elapsed_ns=0
   if active!=model_id:
    if runtime is not None:del runtime,model,processor;torch.cuda.empty_cache()
    t=time.monotonic_ns();runtime=load_model(model_id,config);model_load_elapsed_ns=time.monotonic_ns()-t;active=model_id
   model,processor,prompt,prompt_text=runtime;start=bi*4;indices=list(range(start,start+4));selected=groups[start:start+4];ids=[x['source_group_id'] for x in selected];entries=[pictures[(x,recipient)] for x in ids]
   line,nat_batch=old_batches[(model_id,recipient,bi)]
   if nat_batch['batch_group_ids']!=ids or nat_batch['original_group_indices']!=indices:raise ValueError('natural batch identity mismatch')
   tensors=processor(text=[prompt]*4,images=[x['image'] for x in entries],return_tensors='pt')
   legacy,actual_meta,legacy_hash,canonical,witness=main_inputs.check_batch(tensors,nat_batch,entries,prompt,prompt_text,natroot)
   desired=main_inputs.target(natural,parent,patches,mi,indices,ri,li,condition);replacement=torch.from_numpy(np.ascontiguousarray(desired,dtype='<u2')).view(torch.bfloat16).to('cuda')
   gpu=tensors.to('cuda');seq=ev.start();forward_start=time.monotonic_ns();kind=condition['kind'];dose=condition['dose'];sign=condition['sign']
   nat_ref={'path':'main-batch-records.jsonl','sha256':batch_sha,'line_1based':line,'forward_sequence':nat_batch['forward_sequence']}
   common={'attempt_id':config['attempt_id'],'forward_sequence':seq,'batch_execution_id':seq,'model_id':model_id,'model_index':mi,'recipient':recipient,'batch_index':bi,'batch_group_ids':ids,'original_group_indices':indices,'render_pixel_hashes':[x['pixel_sha256'] for x in entries],'layer':layer,'kind':kind,'dose':dose,'sign':sign,'condition_index':ci,'processor_tensor_metadata':legacy,'actual_processor_tensor_metadata':actual_meta,'legacy_processor_inputs_sha256':legacy_hash,'canonical_processor_inputs_sha256':canonical,'natural_batch_record_ref':nat_ref,'witness_carrier_ref':witness,'forward_started_monotonic_ns':forward_start}
   try:
    logits,states,pre,hook=capture.forward(model,gpu,layer,replacement);torch.cuda.synchronize();observed=capture.bits(states);prebits=capture.bits(pre);values=logits.detach().cpu().numpy().astype('<f4',copy=False);elapsed=time.monotonic_ns()-forward_start
   except Exception as exc:
    reason=repr(exc);ev.failed(seq,{**common,'hook_layer_calls':None,'hook_norm_calls':None,'selected_layer_prewrite_calls':None,'selected_layer_writeback_calls':None,'forward_elapsed_ns':None,'status':'forward_failed','reason':reason},reason);status='forward_failed';break
   old=np.stack([natural[mi,gi,ri,[li,2]] for gi in indices]);old_logits=np.stack([natural_logits[mi,gi,ri] for gi in indices]);reason=main_inputs.gate(kind,observed,li,values,old,old_logits,desired,prebits);rowstatus='gate_failed' if reason else 'pass';hooks={'L8':hook['hook_calls']['L8'],'L16':hook['hook_calls']['L16']}
   batch={**common,'hook_layer_calls':hooks,'hook_norm_calls':hook['hook_calls']['final'],'selected_layer_prewrite_calls':1,'selected_layer_writeback_calls':1,'forward_elapsed_ns':elapsed,'status':rowstatus,'reason':reason};rows=[]
   for off,(group,entry) in enumerate(zip(selected,entries)):
    gi=indices[off];idx=[mi,gi,ri,li,ci];natural_ref=ref('main-natural-bits.npy',[mi,gi,ri,li])
    if kind in ('self','F'):target_ref=ref('main-natural-bits.npy',[mi,gi,ri if kind=='self' else 1-ri,li])
    else:
     di=(14,16).index(dose);si=(-1,1).index(sign);ki=('Q','random').index(kind);index=[mi,gi,li,ri,di,si,ki];slot=int(np.ravel_multi_index(tuple(index),parent.shape[:-1]));target_ref={'file':'main-candidate-bits.npy','index':index,'virtual_stream_sha256':config['virtual_bits_sha256'],'patch_index_ref':{'file':'pairs/index.json','slot':slot,'patch':next((x['patch'] for x in patches if x['slot']==slot),None)}}
    rows.append({**batch,'source_group_id':group['source_group_id'],'original_group_index':gi,'label':group['label'],'batch_offset':off,'pixel_sha256':entry['pixel_sha256'],'prompt_token_position':hook['last_positions'][off],'physical_last_position':hook['physical_last_position'],'prewrite_sha256':hashlib.sha256(np.asarray(prebits[off],dtype='<u2').tobytes()).hexdigest(),'prewrite_matches_natural':bool(np.array_equal(prebits[off],old[off,0])),'natural_ref':natural_ref,'target_ref':target_ref,'actual_writeback_ref':ref('main-actual-bits.npy',idx),'final_ref':ref('main-final-bits.npy',idx),'logits_ref':ref('main-logits.npy',idx),'s':float(values[off,1])-float(values[off,0]) if np.isfinite(values[off]).all() else None})
   ev.finish(seq,mi,indices,ri,li,ci,observed[:,li],observed[:,2],values,rows,batch,reason)
   ev.append('main-timing.jsonl',[{'attempt_id':config['attempt_id'],'forward_sequence':seq,'model_id':model_id,'recipient':recipient,'batch_index':bi,'layer':layer,'kind':kind,'dose':dose,'sign':sign,'batch_started_monotonic_ns':batch_started_ns,'batch_elapsed_ns':time.monotonic_ns()-batch_started_ns,'model_load_elapsed_ns':model_load_elapsed_ns,'forward_elapsed_ns':elapsed}]);timings+=1
   if reason:status='gate_failed';break
  else:
   if ev.attempted!=240000 or timings!=60000 or int(ev.arrays['main-valid.npy'].sum())!=240000:raise ValueError('main coverage mismatch')
   status='pass'
 except Exception as exc:reason=repr(exc);status='incomplete';traceback.print_exc()
 finally:
  if runtime is not None:del runtime
  try:peaks={'max_memory_allocated':int(torch.cuda.max_memory_allocated()),'max_memory_reserved':int(torch.cuda.max_memory_reserved())} if gpu_stats_started else None
  except Exception as exc:peaks=None;status='incomplete';reason='gpu_peak_read_failed: '+repr(exc)
  ev.close(status,reason,pre_sha,config['natural_lock_sha256'],config['numerical_result_lock_sha256'],peaks)
 return status
if __name__=='__main__':
 import argparse
 _p=argparse.ArgumentParser(description='Run the Layer 16 / Layer 8 conflict-direction intervention scoring runner.')
 _p.add_argument('preexecution_json',help='Pre-execution verification lock JSON')
 _p.add_argument('reviewed_release_json',help='Frozen release configuration JSON')
 _p.add_argument('new_output_dir',help='Target output directory')
 _a=_p.parse_args()
 if run(_a.preexecution_json,_a.reviewed_release_json,_a.new_output_dir)!='pass':raise SystemExit(1)
