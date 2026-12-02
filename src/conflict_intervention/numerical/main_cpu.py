"""Draft 600-group CPU materializer. Execution is disabled pending review/release."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import concurrent.futures, gzip, hashlib, importlib.util, json, multiprocessing, pathlib, sys
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
import kernel as k

def digest(path):
 with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def old(root):
 path=root/'runs/conflict_intervention/feas-producer/run.py';spec=importlib.util.spec_from_file_location('old_direction',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def unit_job(job):
 i,unit,meta,groups,natural_path,out,run_attempt,natural_lock_sha,root=job;out=pathlib.Path(out);ROOT=pathlib.Path(root)
 (out/f'cpu-pid-{os.getpid()}.json').write_text(json.dumps({'pid':os.getpid(),'role':'main-candidate-unit'}),encoding='utf8')
 previous=old(ROOT);paths=[unit['source_probe']['path'],unit['assertion_probe']['path'],unit['conflict_probe']['path']]
 ps=[previous.params(ROOT/paths[0]),previous.params(ROOT/paths[1]),previous.params(ROOT/paths[2],'U2')];general=previous.params(ROOT/paths[2],'general')
 ws=np.stack([p['w'] for p in ps]);sigma=np.asarray(meta['sigma'],dtype=np.float64);norms=np.linalg.norm(ws,axis=1);null_rows=ws/norms[:,None]
 qvectors=np.load(ROOT/'runs/conflict_intervention/window-producer/q-vectors.npy',mmap_mode='r');natural=np.load(natural_path,mmap_mode='r')
 bits=np.lib.format.open_memmap(out/'main-candidate-bits.npy',mode='r+');grid,values=k.grid();mi,li=divmod(i,2)
 nominal_q=np.lib.format.open_memmap(out/'main-q-vectors.npy',mode='r+');nominal_random=np.lib.format.open_memmap(out/'main-random-directions.npy',mode='r+')
 nominal_q[i]=qvectors[i,:2];nominal_q.flush()
 row_path=out/f'candidate-unit-{i:02d}.jsonl';control_path=out/f'control-unit-{i:02d}.jsonl';count=0;failures=0
 with row_path.open('x',encoding='utf8',newline='\n') as stream,control_path.open('x',encoding='utf8',newline='\n') as controls:
  for gi,group in enumerate(groups):
   gid=group['source_group_id'];seed_bytes=hashlib.sha256(f"conflict-l16-null-v01|{unit['model_id']}|{unit['layer']}|{gid}".encode()).digest()[:16]
   seed=int.from_bytes(seed_bytes,'little');z=np.random.Generator(np.random.PCG64(seed)).standard_normal(2048);projected,null_rank,_=previous.project(null_rows,z);null_norm=float(np.linalg.norm(projected));direction=projected/null_norm if null_norm>1e-12 and np.isfinite(null_norm) else None
   if direction is not None:nominal_random[i,gi]=direction
   for ri,view in enumerate(('REAL','FAKE')):
    raw=np.array(natural[mi,gi,ri,li],copy=True);h=previous.expand(raw)
    for control,donor in (('self',ri),('F',1-ri)):
     ref=np.array(natural[mi,gi,donor,li],copy=True);d=previous.expand(ref);probe=[float(np.add(k.dot(p['w'],d),p['b'])) for p in ps+[general]]
     finite=bool(np.isfinite(probe).all());row={'stage':'main','run_attempt':run_attempt,'source_lock':{'kind':'main_natural','sha256':natural_lock_sha},'batch_execution_id':None,'forward_sequence':None,'model_id':unit['model_id'],'source_group_id':gid,'label':group['label'],'recipient_view':view,'layer':unit['layer'],'condition':'main_candidate_'+control,'natural_bits_ref':{'array':'main_natural_bits','index':[mi,gi,ri]},'source_ref':{'array':'main_natural_bits','index':[mi,gi,donor,li]},'probe_values':probe if finite else None,'status':'pass' if finite else 'fail','reason':None if finite else 'nonfinite_probe','eligibility':finite}
     controls.write(json.dumps(row,allow_nan=False)+'\n');failures+=not finite
    for di,dose in enumerate((14,16)):
     for si,sign in enumerate((-1,1)):
      target=np.multiply(np.multiply(np.float64(sign),np.float64(dose)),sigma[2]);qnom=np.array(qvectors[i,di,si],copy=True)
      try:q=k.search(h,qnom,ws,sigma,target,'Q',grid,values)
      except ValueError as exc:q=None;qerror=str(exc)
      qpass=q is not None and q['termination']=='pass' and q['final'].get('pass',False)
      qnorm=None if q is None else q['final'].get('actual_norm')
      r=None;rnom=None;rerror='Q_not_constructible' if q is None else 'random_projection_too_small' if direction is None else 'Q_zero_or_nonfinite_actual'
      if qnorm is not None and qnorm>0 and direction is not None:
       rnom=np.multiply(np.multiply(np.float64(sign),np.float64(qnorm)),direction)
       try:r=k.search(h,rnom,ws,sigma,np.float64(0),'random',grid,values,np.float64(qnorm))
       except ValueError as exc:rerror=str(exc)
      for ki,(kind,result) in enumerate((('Q',q),('random',r))):
       error=qerror if kind=='Q' and q is None else rerror if kind=='random' and r is None else None
       if kind=='Q':status='unconstructible' if result is None or result['termination']=='unconstructible' else 'pass' if qpass else 'arithmetic_inconsistency' if result['termination']=='arithmetic_inconsistency' else 'fail'
       elif q is None or direction is None or qnorm is None or qnorm<=0:status='not_evaluated'
       elif result is None:status='unconstructible' if qpass else 'Q_failed'
       else:status=k.qualify_random(qpass,result['termination'],result['final'].get('pass',False))
       index=[mi,gi,li,ri,di,si,ki]
       if result is not None:bits[tuple(index)]=result['bits']
       nominal=qnom if kind=='Q' else rnom
       final={} if result is None else result['final'];qvalues=final.get('q',[None,None,None])
       row={'stage':'main','run_attempt':run_attempt,'source_lock':{'kind':'main_natural','sha256':natural_lock_sha},'batch_execution_id':None,'forward_sequence':None,'condition':'main_candidate_'+kind,'model_id':unit['model_id'],'source_group_id':gid,'label':group['label'],'recipient_view':view,'layer':unit['layer'],'dose_sigma':dose,'sign':sign,'kind':kind,'natural_bits_ref':{'array':'main_natural_bits','index':[mi,gi,ri]},'candidate_bits_ref':None if result is None else {'array':'main_candidate_bits','index':index},'initial_bits_sha256':None if result is None else hashlib.sha256(result['initial'].astype('<u2').tobytes()).hexdigest(),'sigma_source':float(sigma[0]),'sigma_assertion':float(sigma[1]),'sigma_conflict':float(sigma[2]),'nominal_ref':None if nominal is None else {'source':'runs/conflict_intervention/window-producer/q-vectors.npy' if kind=='Q' else 'PCG64 projected direction','sha256_float64':hashlib.sha256(np.asarray(nominal,dtype='<f8').tobytes()).hexdigest()},'random_seed':seed_bytes.hex(),'projection_rank':meta['projection_rank'],'null_rank':null_rank,'q_target':float(target) if kind=='Q' else qnorm,'delta_source':qvalues[0],'delta_assertion':qvalues[1],'delta_conflict':qvalues[2],'state_norm':final.get('state_norm'),'nominal_norm':final.get('nominal_norm'),'actual_norm':final.get('actual_norm'),'ratio':final.get('ratio'),'cosine':final.get('cosine'),'gates':None if result is None else {'initial':result['initial_state'],'final':final},'search_trace':[] if result is None else result['trace'],'status':status,'reason':error if result is None else 'Q_failed' if status=='Q_failed' else result['termination'],'algorithm_termination':None if result is None else result['termination'],'eligibility':status=='pass'}
       stream.write(json.dumps(row,allow_nan=False)+'\n');count+=1;failures+=status!='pass'
   stream.flush();controls.flush();bits.flush();nominal_random.flush()
 return {'unit':i,'rows':count,'failures':failures,'candidate_rows':str(row_path),'control_rows':str(control_path)}

def materialize(groups,natural_lock,output,units,oldunits,run_attempt,natural_lock_path,root):
 """Called only by a later reviewed/locked entry; caller verifies natural lock."""
 out=pathlib.Path(output);natural_path=natural_lock['files']['main-natural-bits.npy']['path']
 if len(groups)!=600 or len(units)!=20 or len(oldunits)!=20:raise ValueError('input dimensions')
 if any((u['model_id'],u['layer'])!=(o['model_id'],o['layer']) for u,o in zip(units,oldunits)):raise ValueError('frozen model/layer unit order mismatch')
 np.lib.format.open_memmap(out/'main-candidate-bits.npy',mode='w+',dtype='<u2',shape=(10,600,2,2,2,2,2,2048)).flush()
 np.lib.format.open_memmap(out/'main-q-vectors.npy',mode='w+',dtype='<f8',shape=(20,2,2,2048)).flush()
 np.lib.format.open_memmap(out/'main-random-directions.npy',mode='w+',dtype='<f8',shape=(20,600,2048)).flush()
 natural_lock_sha=digest(natural_lock_path)
 with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:
  reports=list(pool.map(unit_job,((i,u,oldunits[i],groups,natural_path,str(out),run_attempt,natural_lock_sha,str(root)) for i,u in enumerate(units))))
 return reports

