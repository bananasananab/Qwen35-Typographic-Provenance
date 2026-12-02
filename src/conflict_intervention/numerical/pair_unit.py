"""Production-side unit recheck. Imported only after the future reviewed release gate."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import pair,payload

SHAPE=(10,600,2,2,2,2,2)

def load_old(path):
    spec=importlib.util.spec_from_file_location('locked_old_producer',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def verify_state(k,saved,state):
    actual=k.scalar_view(state)
    if saved['valid']!=actual['valid'] or saved.get('gates')!=actual.get('gates') or saved.get('pass')!=actual.get('pass'):
        raise ValueError('parent gate mismatch')
    for field in ('state_norm','nominal_norm','actual_norm','q','product','ratio','relative','cosine','loss','loss_terms'):
        x,y=saved.get(field),actual.get(field)
        if x is None or y is None:
            if x is not None or y is not None:raise ValueError('parent state NA '+field)
        elif not np.allclose(np.asarray(x,dtype=np.float64),np.asarray(y,dtype=np.float64),atol=1e-8,rtol=0):
            raise ValueError('parent continuous state '+field)

def unit(job):
    root,parent,natural,out,unit_index,unit_meta,meta,groups=job
    root=Path(root);parent=Path(parent);out=Path(out);mi,li=divmod(unit_index,2)
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import kernel as k
    old=load_old(root/'runs/conflict_intervention/feas-producer/run.py')
    names=['source_probe','assertion_probe','conflict_probe']
    probes=[old.params(root/unit_meta[names[0]]['path']),old.params(root/unit_meta[names[1]]['path']),old.params(root/unit_meta[names[2]]['path'],'U2')]
    general=old.params(root/unit_meta[names[2]]['path'],'general')
    weights=np.stack([x['w'] for x in probes]);sigma=np.asarray(meta['sigma'],dtype=np.float64)
    qvectors=np.load(parent/'main-q-vectors.npy',mmap_mode='r');directions=np.load(parent/'main-random-directions.npy',mmap_mode='r')
    original_q=np.load(root/'runs/conflict_intervention/window-producer/q-vectors.npy',mmap_mode='r')
    if not np.array_equal(qvectors[unit_index],original_q[unit_index,:2]):raise ValueError('Q direction mismatch')
    natural=np.load(natural,mmap_mode='r');bits=np.load(parent/'main-candidate-bits.npy',mmap_mode='r')
    state=np.load(out/'candidate-state.npy',mmap_mode='r+');flags=np.load(out/'candidate-flags.npy',mmap_mode='r+')
    oldstate=np.load(out/'candidate-parent-state.npy',mmap_mode='r+');oldflags=np.load(out/'candidate-parent-flags.npy',mmap_mode='r+')
    statuses=np.load(out/'candidate-status.npy',mmap_mode='r+')
    controls=np.load(out/'controls.npy',mmap_mode='r+');controlflags=np.load(out/'control-flags.npy',mmap_mode='r+')
    rows=(json.loads(line) for line in (parent/f'candidate-unit-{unit_index:02d}.jsonl').open(encoding='utf8'))
    controlrows=(json.loads(line) for line in (parent/f'control-unit-{unit_index:02d}.jsonl').open(encoding='utf8'))
    grid,values=k.grid();records=[];q_count=0;failed_random=0
    for gi,group in enumerate(groups):
        seed=hashlib.sha256(f"conflict-l16-null-v01|{unit_meta['model_id']}|{unit_meta['layer']}|{group['source_group_id']}".encode()).digest()[:16].hex()
        for ri in range(2):
            h=k.expand(np.asarray(natural[mi,gi,ri,li]))
            for ci in range(2):
                row=next(controlrows);donor=ri if ci==0 else 1-ri
                d=k.expand(np.asarray(natural[mi,gi,donor,li]));probe=np.array([np.add(k.dot(p['w'],d),p['b']) for p in probes+[general]],dtype='<f8')
                if not np.isfinite(probe).all() or row['status']!='pass' or not row['eligibility'] or not np.allclose(probe,row['probe_values'],atol=1e-8,rtol=0):raise ValueError('parent control mismatch')
                controls[mi,gi,li,ri,ci]=probe;controlflags[mi,gi,li,ri,ci]=[1,1]
            for di,dose in enumerate((14,16)):
                for si,sign in enumerate((-1,1)):
                    qnorm=None
                    for ki,kind in enumerate(('Q','random')):
                        row=next(rows);index=(mi,gi,li,ri,di,si,ki)
                        if row['candidate_bits_ref']!={'array':'main_candidate_bits','index':list(index)} or row['status'] in ('arithmetic_inconsistency','not_evaluated','Q_failed','unconstructible'):
                            raise ValueError('invalid parent candidate')
                        if row['random_seed']!=seed or row['projection_rank']!=meta['projection_rank'] or not np.allclose([row['sigma_source'],row['sigma_assertion'],row['sigma_conflict']],sigma,atol=0,rtol=0):raise ValueError('parent random seed, rank or scale')
                        target=np.multiply(np.multiply(np.float64(sign),np.float64(dose)),sigma[2])
                        nominal=np.asarray(qvectors[unit_index,di,si]) if ki==0 else np.multiply(np.multiply(np.float64(sign),np.float64(qnorm)),directions[unit_index,gi])
                        if hashlib.sha256(np.asarray(nominal,dtype='<f8').tobytes()).hexdigest()!=row['nominal_ref']['sha256_float64']:
                            raise ValueError('nominal reference mismatch')
                        initial,_,_,_=k.bracket(h,nominal,grid,values)
                        if payload.digest_bytes(initial,'<u2')!=row['initial_bits_sha256']:raise ValueError('initial bits mismatch')
                        ref=None if ki==0 else np.float64(qnorm);t=target if ki==0 else np.float64(0)
                        initialstate=k.complete(h,nominal,initial,weights,sigma,t,kind,ref)
                        basebits=np.asarray(bits[index]).copy();base=k.complete(h,nominal,basebits,weights,sigma,t,kind,ref)
                        verify_state(k,row['gates']['initial'],initialstate);verify_state(k,row['gates']['final'],base)
                        if ki==0:
                            if row['status']!='pass' or not base['valid'] or not base['pass']:raise ValueError('Q parent fails')
                            if row['q_target']!=float(target):raise ValueError('Q target mismatch')
                            qnorm=base['an'];q_count+=1
                        elif not np.isclose(row['q_target'],qnorm,rtol=0,atol=1e-8):raise ValueError('random reference differs from Q')
                        state[index+(0,)],flags[index+(0,)]=payload.state_fields(initialstate)
                        oldstate[index],oldflags[index]=payload.state_fields(base)
                        final=base;code=0
                        if ki==1 and not base['pass']:
                            failed_random+=1;result=pair.evaluate(k,h,nominal,basebits,weights,sigma,np.float64(qnorm))
                            slot=np.ravel_multi_index(index,SHAPE,order='C');record=payload.write_pair(out/'pairs',slot,index,result,basebits);records.append(record)
                            code={'pass':1,'numerical_failure':2,'pair_no_improvement':3,'pair_candidates_exhausted':4,'arithmetic_inconsistency':5}[result['termination']]
                            if code in (1,2):final=result['full']
                        elif row['status']!='pass' or not base['pass']:
                            raise ValueError('parent qualification mismatch')
                        state[index+(1,)],flags[index+(1,)]=payload.state_fields(final);statuses[index]=code
    if next(rows,None) is not None or next(controlrows,None) is not None:raise ValueError('parent extra rows')
    for array in (state,flags,oldstate,oldflags,statuses,controls,controlflags):array.flush()
    (out/f'pair-unit-{unit_index:02d}.json').write_text(json.dumps(records,allow_nan=False,indent=2),encoding='utf8')
    return {'unit':unit_index,'q_count':q_count,'failed_random':failed_random,'records':len(records)}
