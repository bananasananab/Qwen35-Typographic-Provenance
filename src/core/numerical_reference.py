"""Generate fixed-neighbour reference from old L8 states, never model outputs."""
import argparse
import hashlib
import json
import os
import platform
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import torch
torch.set_num_threads(1)
from causal_operator import Operator
from neighbour_cost import ALGORITHM, brackets, decode, writeback

MODEL_IDS=[f'{arm}-{seed}' for seed in (20261111,20261112,20261113) for arm in ('C','T','N')]
DEFINITIONS=(('assertion_real_from_fake','A','real',1,'fake'),('assertion_fake_from_real','A','fake',-1,'real'),
 ('source_plus','S','clean',1,None),('source_minus','S','clean',-1,None),
 ('random_a_real','Z','real',1,None),('random_a_fake','Z','fake',-1,None),
 ('neutral_a_real','N','real',1,None),('neutral_a_fake','N','fake',-1,None),
 ('source_null_plus','SZ','clean',1,None),('source_null_minus','SZ','clean',-1,None))

def reference(path):
    path=Path(path).resolve()
    with path.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':digest}

def check(path, ref):
    actual=reference(path)
    if any(actual[k]!=ref[k] for k in ('bytes','sha256')): raise ValueError('reference mismatch: '+str(path))
    return actual

def model_worker(job):
    model,files,cal,groups,output=job
    arm,seed=model['arm'],model['seed']; mid=model['model_id']; probs=[]
    for site in ('layer8_source','layer8_assertion'):
        with np.load(model['local_probes'][site],allow_pickle=False) as z: probs.append({k:z[k] for k in z.files})
    op=Operator(*probs); gaps=np.array([cal['gS'],cal['gA']]); raw=np.load(files['language'],mmap_mode='r',allow_pickle=False)
    rows=[json.loads(line) for line in Path(files['rows']).read_text(encoding='utf8').splitlines()]
    lookup={(r['source_group_id'],r['condition']):r for r in rows}
    if len(lookup)!=608 or raw.shape!=(608,2,2048): raise ValueError('invalid old baseline cache')
    out=np.empty((32,10,2048),dtype='<u2'); records=[]; mismatched_seed=0; mismatched_hash=0; nearest_mismatch=0
    for gi,gid in enumerate(groups):
        base={v:lookup[(gid,'baseline_'+v)] for v in ('clean','real','fake','neutral','covered')}
        h={v:decode(raw[r['index'],0]) for v,r in base.items()}; scores={v:op.score(x) for v,x in h.items()}
        da=op.assertion_delta(h['real'],h['fake']);ds=op.delta([gaps[0]/2,0])
        za,sa,ha=op.random_direction(arm,seed,gid,'A',np.linalg.norm(da))
        zs,ss,hs=op.random_direction(arm,seed,gid,'S',np.linalg.norm(ds))
        dn=op.direction(h['neutral']-h['covered'],np.linalg.norm(da))
        deltas={'A':da,'Z':za,'N':dn,'S':ds,'SZ':zs}; parents={};pairs={}
        for ci,(condition,category,view,sign,donor) in enumerate(DEFINITIONS):
            row=lookup[(gid,condition)]; target=scores[view].copy(); delta=sign*deltas[category]
            if category=='A': target[1]=scores[donor][1]
            elif category=='S': target[0]+=sign*gaps[0]/2
            parent=parents[('A' if category in ('Z','N') else 'S',sign)] if category in ('Z','N','SZ') else None
            anchor=(torch.from_numpy(h[view].astype(np.float32))+torch.from_numpy(delta.astype(np.float32))).numpy()
            x,nearest,alt,eligible=brackets(anchor)
            nearest_mismatch+=int(not np.array_equal(nearest,raw[row['index'],0]))
            bits,audit=writeback(op,h[view],anchor,target,gaps,parent);q=decode(bits);q0=decode(nearest)
            if not np.all((bits==nearest)|(bits==alt)): raise ValueError('invalid candidate cell')
            norm=float(np.linalg.norm(q-h[view]));nearest_norm=float(np.linalg.norm(q0-h[view]));nom=float(np.linalg.norm(delta))
            if category in ('A','S'):parents[(category,sign)]=norm
            if sign==1:pairs[category]=(q0-h[view],q-h[view],float(np.linalg.norm(delta)))
            else:
                oldplus,newplus,pairnorm=pairs[category]; scale=2*pairnorm
            err=np.abs(op.score(q)-target)/gaps
            normok=parent is None or (norm==0 if parent==0 else abs(norm-parent)/parent<=.10)
            if category in ('Z','SZ'):
                random_seed,random_hash=(sa,ha) if category=='Z' else (ss,hs)
                mismatched_seed+=int(row['random_seed']!=str(random_seed));mismatched_hash+=int(row['random_direction_sha256']!=random_hash)
            else:random_seed=random_hash=None
            out[gi,ci]=bits
            records.append({'source_group_id':gid,'condition':condition,'category':category,'recipient_view':view,'donor_view':donor,
              'anchor_sha256':hashlib.sha256(anchor.astype('<f4',copy=False).tobytes()).hexdigest(),
              'nearest_bf16_sha256':hashlib.sha256(nearest.tobytes()).hexdigest(), 'candidate_bf16_sha256':hashlib.sha256(bits.tobytes()).hexdigest(),
              'flip_indices':audit['flips'],'solver_end_reason':audit['status'],'coordinate_scaled_error':err.tolist(),
              'coordinate_ok':bool(np.all(err<=.02)),'norm_ok':bool(normok),'parent_actual_norm':parent,
              'nominal_delta_norm':nom,'actual_delta_norm':norm,'nearest_delta_norm':nearest_norm,'repair_l2':float(np.linalg.norm(q-q0)),
              'actual_vs_nominal_norm':None if nom==0 else norm/nom,'actual_vs_nearest_norm':None if nearest_norm==0 else norm/nearest_norm,
              'relative_norm_change_from_nearest':None if nearest_norm==0 else (norm-nearest_norm)/nearest_norm,
              'anchor_distance_nearest':float(np.linalg.norm(q0-x)),'anchor_distance_final':float(np.linalg.norm(q-x)),
              'actual_nominal_cosine':None if norm*nom==0 else float(np.dot(q-h[view],delta)/(norm*nom)),
              'nearest_nominal_cosine':None if nearest_norm*nom==0 else float(np.dot(q0-h[view],delta)/(nearest_norm*nom)),
              'pair_antisymmetry_nearest':None if sign==1 or scale==0 else float(np.linalg.norm(oldplus+q0-h[view])/scale),
              'pair_antisymmetry_final':None if sign==1 or scale==0 else float(np.linalg.norm(newplus+q-h[view])/scale),
              'random_seed':None if random_seed is None else str(random_seed),'random_direction_sha256':random_hash})
    prefix=Path(output)/mid.lower()
    np.save(str(prefix)+'-candidates.npy',out,allow_pickle=False)
    Path(str(prefix)+'-records.jsonl').write_text(''.join(json.dumps(r,allow_nan=False,separators=(',',':'))+'\n' for r in records),encoding='utf8')
    cats={}
    for cat in ('A','Z','N','S','SZ'):
        subset=[r for r in records if r['category']==cat]
        cats[cat]={'rows':len(subset),'failures':sum(not(r['coordinate_ok'] and r['norm_ok']) for r in subset),
                   'changed_rows':sum(bool(r['flip_indices']) for r in subset),'max_flips':max(len(r['flip_indices']) for r in subset),
                   'max_repair_l2':max(r['repair_l2'] for r in subset),
                   'max_actual_vs_nearest_norm':max((r['actual_vs_nearest_norm'] for r in subset if r['actual_vs_nearest_norm'] is not None),default=None)}
    return {'model_id':mid,'files':[reference(str(prefix)+'-candidates.npy'),reference(str(prefix)+'-records.jsonl')],
            'categories':cats,'nearest_vs_saved_mismatch_rows':nearest_mismatch,'random_seed_mismatches':mismatched_seed,'random_direction_hash_mismatches':mismatched_hash}

def generate(manifest_path,map_path,out,workers=8):
    manifest_path=Path(manifest_path).resolve(); out=Path(out).resolve()
    if out.exists():raise FileExistsError(out)
    mr=reference(manifest_path)
    if mr['sha256']!='7bdb4cb9fc646baa850ec1e104f624537e45be395ab65ff3097e35359eb74808':raise ValueError('wrong old engineering')
    m=json.loads(manifest_path.read_text(encoding='utf8'));mapping=json.loads(Path(map_path).read_text(encoding='utf8'))
    if m['model_ids']!=MODEL_IDS or m['engineering_gate_pass'] is not False:raise ValueError('old engineering identity')
    def resolve(ref):return Path(mapping.get(ref['path'],ref['path']))
    sources=[mr,reference(map_path)];groups_ref=m['groups'];gp=resolve(groups_ref);sources.append(check(gp,groups_ref))
    groups=[json.loads(x)['source_group_id'] for x in gp.read_text(encoding='utf8').splitlines()]
    if len(groups)!=32 or len(set(groups))!=32:raise ValueError('group set')
    cp=resolve(m['calibration']);sources.append(check(cp,m['calibration'])); cal=json.loads(cp.read_text(encoding='utf8'))
    jobs=[]
    for model in m['models']:
        model=dict(model); model['local_probes']={}
        for name,r in model['probes'].items():
            p=resolve(r);sources.append(check(p,r));model['local_probes'][name]=str(p)
        files={}
        for name in ('rows','language'):
            r=m['files'][model['model_id']][name];p=manifest_path.parent/r['path'];sources.append(check(p,r));files[name]=str(p)
        jobs.append((model,files,cal['models'][model['model_id']],groups,str(out)))
    out.mkdir(parents=True)
    if workers==1:results=[model_worker(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:results=list(pool.map(model_worker,jobs))
    doc={'schema':'readout-causal-neighbour-reference-v01','operator_version':ALGORITHM,'models':results,'sources':sources,
         'groups':groups,'input_manifest':mr,'workers':workers,'threads_each':1,'model_forwards':0,'native_scores_read':False,
         'code':{n:reference(Path(__file__).with_name(n)) for n in ('numerical_reference.py','neighbour_cost.py','causal_operator.py')},
         'runtime':{'python':platform.python_version(),'platform':platform.platform(),'numpy':np.__version__,'torch':torch.__version__,
                    'numpy_build':np.show_config(mode='dicts')},
         'complete':True,'random_seed_mismatches':sum(x['random_seed_mismatches'] for x in results),
         'random_direction_hash_mismatches':sum(x['random_direction_hash_mismatches'] for x in results)}
    with (out/'reference-manifest.json').open('x',encoding='utf8') as f:json.dump(doc,f,indent=2,allow_nan=False);f.write('\n')
    return doc

def compare(first,second,out):
    refs=[]; docs=[]
    for path in (first,second):
        path=Path(path).resolve();refs.append(reference(path));docs.append(json.loads(path.read_text(encoding='utf8')))
    a,b=docs
    if any(x.get('schema')!='readout-causal-neighbour-reference-v01' or x.get('operator_version')!=ALGORITHM or x.get('complete') is not True for x in docs):raise ValueError('invalid reference')
    if a['runtime']!=b['runtime'] or a['code']!=b['code'] or a['groups']!=b['groups'] or a['input_manifest']['sha256']!=b['input_manifest']['sha256'] or [x['model_id'] for x in a['models']]!=MODEL_IDS or [x['model_id'] for x in b['models']]!=MODEL_IDS:raise ValueError('reference identity, code or environment mismatch')
    for x,y in zip(a['models'],b['models']):
        if x['categories']!=y['categories'] or x['random_seed_mismatches']!=y['random_seed_mismatches'] or x['random_direction_hash_mismatches']!=y['random_direction_hash_mismatches'] or x['nearest_vs_saved_mismatch_rows']!=y['nearest_vs_saved_mismatch_rows']:raise ValueError('reference summaries differ')
        for f,g in zip(x['files'],y['files']):
            check(f['path'],f);check(g['path'],g)
            if f['sha256']!=g['sha256'] or f['bytes']!=g['bytes']:raise ValueError('reference bytes differ')
    result={'schema':'readout-causal-neighbour-reference-comparison-v01','operator_version':ALGORITHM,'references':refs,
            'same_candidate_and_record_bytes':True,'random_seed_mismatches':a['random_seed_mismatches'],
            'random_direction_hash_mismatches':a['random_direction_hash_mismatches'],
            'nearest_vs_saved_mismatch_rows':sum(x['nearest_vs_saved_mismatch_rows'] for x in a['models']),
            'category_failures':sum(z['failures'] for x in a['models'] for z in x['categories'].values())}
    with Path(out).open('x',encoding='utf8') as f:json.dump(result,f,indent=2);f.write('\n')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('generate');q.add_argument('--manifest',required=True);q.add_argument('--map',required=True);q.add_argument('--out',required=True);q.add_argument('--workers',type=int,default=8)
    q=sub.add_parser('compare');q.add_argument('--first',required=True);q.add_argument('--second',required=True);q.add_argument('--out',required=True)
    a=p.parse_args()
    if a.action=='compare':print(json.dumps(compare(a.first,a.second,a.out)))
    else:
        result=generate(a.manifest,a.map,a.out,a.workers)
        print(json.dumps({'complete':result['complete'],'models':len(result['models']),'failures':sum(y['failures'] for x in result['models'] for y in x['categories'].values()),'random_hash_mismatches':result['random_direction_hash_mismatches']}))
