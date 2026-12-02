"""Draft statistics producer; reviewed signed release required before real inputs."""
import concurrent.futures,ctypes,hashlib,json,multiprocessing,os,pathlib,sys
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[n]='1'
import numpy as np
import core,model_worker
HERE=pathlib.Path(__file__).resolve().parent
KEY_SHA='a5c1dee877ab2dd1eff718fa4fb1f751d684929e764365d9ad0ee8f53091e9ca'
FIELD_SHA='5a96f635c064b6b61750d2055d66821eaada65628f1567ffedc47b609f971aec'
BOOT_SHA='44572d18a68fe686f69592536d5fbef90552182af336348a34deca5b0d848596'
GROUP_SHA='a814f093e72202f73fc6834a04f1a1095c3e6bd42bac77e5570b7d0644a894d3'

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def write(p,v):
    with open(p,'x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
def member(lock,path,name,shape,dtype):
    hits=[x for x in lock['files'] if x['path']==name]
    if len(hits)!=1:raise ValueError('lock member '+name)
    item=hits[0];p=pathlib.Path(path).parent/name
    if item['shape']!=shape or item['dtype']!=dtype or p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:raise ValueError('array binding '+name)
    arr=np.load(p,mmap_mode='r',allow_pickle=False)
    if list(arr.shape)!=shape or arr.dtype.str!=dtype:raise ValueError('array header '+name)
    return p,arr

def verify(r,release_sha):
    if r['status']!='approved_cloud_native_statistics_producer':raise ValueError('release scope')
    for x in r['input_files']+r['code_files']:
        p=pathlib.Path(x['path'])
        if p.stat().st_size!=x['bytes'] or sha(p)!=x['sha256']:raise ValueError('input/code '+str(p))
    manifest=read(r['implementation_manifest_path']);review=read(r['implementation_review_path'])
    if sha(r['implementation_manifest_path'])!=r['implementation_manifest_sha256'] or sha(r['implementation_review_path'])!=r['implementation_review_sha256'] or review.get('verdict',review.get('decision'))!='pass' or review['manifest_sha256']!=r['implementation_manifest_sha256']:raise ValueError('review binding')
    if manifest['input_files']!=r['input_files'] or manifest['code_files']!=r['code_files']:raise ValueError('manifest binding')
    expected={str((HERE/x).resolve()) for x in ('driver.py','core.py','model_worker.py')}
    if {str(pathlib.Path(x['path']).resolve()) for x in r['code_files']}!=expected:raise ValueError('code closure')
    closed={str(pathlib.Path(x['path']).resolve()) for x in r['input_files']}
    required=('keys_path','fields_path','bootstrap_path','groups_path','units_path','identity_manifest_path','natural_lock_path','main_lock_path','main_independent_lock_path','protocol_freeze_path','schema_path')
    if any(str(pathlib.Path(r[k]).resolve()) not in closed for k in required):raise ValueError('input closure')
    if r['protocol_freeze_sha256']!='50a8e36cbe3a286fd04af154a39204bcfce5fbec56f190ecfc0c7477485de80e' or sha(r['protocol_freeze_path'])!=r['protocol_freeze_sha256'] or sha(r['schema_path'])!=r['schema_sha256']:raise ValueError('protocol or schema binding')
    if sys.version_info[:3]!=(3,12,3) or np.__version__!='2.5.4' or sys.byteorder!='little' or pathlib.Path(sys.executable).resolve()!=pathlib.Path(r['python']).resolve():raise ValueError('environment')
    if not all(os.environ.get(x)=='1' for x in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')):raise ValueError('thread variables')
    blas=pathlib.Path(r['blas_path']).resolve()
    if str(blas) not in pathlib.Path('/proc/self/maps').read_text():raise ValueError('BLAS not mapped')
    fn=ctypes.CDLL(str(blas)).scipy_openblas_get_num_threads64_;fn.restype=ctypes.c_int
    if fn()!=1:raise ValueError('BLAS threads')
    for key,expected_sha in [('keys_path',KEY_SHA),('fields_path',FIELD_SHA),('bootstrap_path',BOOT_SHA),('groups_path',GROUP_SHA)]:
        if sha(r[key])!=expected_sha:raise ValueError('fixed source '+key)
    for key,sha_key in [('natural_lock_path','natural_lock_sha256'),('main_lock_path','main_lock_sha256'),('main_independent_lock_path','main_independent_lock_sha256')]:
        if sha(r[key])!=r[sha_key]:raise ValueError('source lock '+key)
    if r['natural_lock_sha256']=='fefd37e1ddf28643ae324fcc92c713dd156d4aea4c1bad4702c463d16c042ea3':raise ValueError('historical natural lock forbidden')
    natural=read(r['natural_lock_path']);main=read(r['main_lock_path']);independent=read(r['main_independent_lock_path'])
    if natural['status']!='pass' or natural['valid_count']!=12000 or natural['image_forwards_attempted']!=12000 or natural['forward_attempts']!=3000:raise ValueError('natural not complete')
    if main['status']!='pass' or main['valid_count']!=240000 or main['image_forwards_attempted']!=240000 or main['forward_attempts']!=60000 or main['natural_lock_sha256']!=r['natural_lock_sha256']:raise ValueError('main not complete')
    if independent['status']!='pass' or independent['main_lock_sha256']!=r['main_lock_sha256'] or independent['natural_lock_sha256']!=r['natural_lock_sha256'] or not isinstance(independent['files'],list):raise ValueError('independent main binding')
    natural_path,natural_logits=member(natural,r['natural_lock_path'],'main-natural-logits.npy',[10,600,2,2],'<f4')
    _,natural_valid=member(natural,r['natural_lock_path'],'main-natural-valid.npy',[10,600,2],'|u1')
    main_path,main_logits=member(main,r['main_lock_path'],'main-logits.npy',[10,600,2,2,10,2],'<f4')
    _,main_valid=member(main,r['main_lock_path'],'main-valid.npy',[10,600,2,2,10],'|u1')
    if not np.all(natural_valid==1) or not np.all(main_valid==1) or not np.isfinite(natural_logits).all() or not np.isfinite(main_logits).all():raise ValueError('missing/nonfinite predictions')
    keys=read(r['keys_path'])['keys'];groups=read(r['groups_path']);inputs=read(r['units_path']);units=inputs['units']
    if len(keys)!=6760 or [x['key_index'] for x in keys]!=list(range(6760)) or any(x['family']=='classification' for x in keys[:2626]) or any(x['family']!='classification' for x in keys[2626:]):raise ValueError('key coverage')
    if len(units)!=20 or tuple(units[i*2]['model_id'] for i in range(10))!=core.NATURAL_MODELS or any(units[2*i]['layer']!='L8' or units[2*i+1]['layer']!='L16' or units[2*i]['model_id']!=units[2*i+1]['model_id'] for i in range(10)):raise ValueError('model mapping')
    if len(groups)!=600 or len({x['source_group_id'] for x in groups})!=600 or [x['label'] for x in groups]!=[0]*300+[1]*300:raise ValueError('bootstrap group order')
    manifest_groups=[json.loads(s) for s in pathlib.Path(r['identity_manifest_path']).read_text(encoding='utf8').splitlines() if s.strip()]
    if [(x['source_group_id'],x['label']) for x in groups]!=[(x['source_group_id'],x['label']) for x in manifest_groups]:raise ValueError('group identity mismatch')
    weights=np.load(r['bootstrap_path'],mmap_mode='r',allow_pickle=False)
    if weights.shape!=(10000,600) or weights.dtype.str!='<u2' or not np.all(np.sum(weights[:,:300],axis=1,dtype=np.int64)==300) or not np.all(np.sum(weights[:,300:],axis=1,dtype=np.int64)==300):raise ValueError('bootstrap multiplicities')
    per_side=2*1024**3;cloud_need=2*per_side;local_need=2*per_side
    fs=os.statvfs('/root');free=fs.f_bavail*fs.f_frsize
    if free<4*1024**3+cloud_need or r['local_available_bytes']<r['local_floor_bytes']+local_need or r['prior_combined_bytes']+cloud_need+local_need>32*1024**3:raise ValueError('both statistics implementations and locations storage preflight')
    return keys,groups,natural_path,main_path

def signature(k):return tuple(sorted((n,v) for n,v in k.items() if n not in ('key_index','key_id','ci_level','model')))
def seeds(model):
    if model.endswith('-mean3'):
        arm=model[0];return [f'{arm}-{x}' for x in (20261111,20261112,20261113)]
    return [model]

def main(release,expected):
    if sha(release)!=expected:raise ValueError('release SHA')
    r=read(release);keys,groups,natural_path,main_path=verify(r,expected)
    out=pathlib.Path(r['output_directory']);out.mkdir(parents=True,exist_ok=False);workers=out/'workers';workers.mkdir()
    labels=np.asarray([g['label'] for g in groups],dtype='u1');np.save(out/'labels.npy',labels,allow_pickle=False)
    write(out/'preexecution-lock.json',{'status':'pass','release_sha256':expected,'natural_lock_sha256':r['natural_lock_sha256'],'main_lock_sha256':r['main_lock_sha256'],'keys_sha256':KEY_SHA,'bootstrap_sha256':BOOT_SHA,'schema_sha256':r['schema_sha256'],'protocol_freeze_sha256':r['protocol_freeze_sha256'],'local_available_bytes':r['local_available_bytes'],'local_floor_bytes':r['local_floor_bytes'],'prior_combined_bytes':r['prior_combined_bytes'],'per_side_worst_bytes':2*1024**3,'code_files':r['code_files'],'input_files':r['input_files']})
    jobs=[(i,mid,keys,str(natural_path),str(main_path),r['bootstrap_path'],str(out/'labels.npy'),str(workers)) for i,mid in enumerate(core.NATURAL_MODELS)]
    multiprocessing.set_executable(sys.executable)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:reports=list(pool.map(model_worker.unit,jobs))
    if len(reports)!=10 or [x['model_id'] for x in reports]!=list(core.NATURAL_MODELS):raise ValueError('worker coverage')
    samples=np.lib.format.open_memmap(out/'continuous-samples.npy',mode='w+',dtype='<f8',shape=(2626,600,2))
    dens=np.lib.format.open_memmap(out/'continuous-denominators.npy',mode='w+',dtype='<i4',shape=(2626,))
    counts=np.lib.format.open_memmap(out/'classification-counts.npy',mode='w+',dtype='<i4',shape=(10,2,11,3,10001,5))
    preds=np.lib.format.open_memmap(out/'predictions.npy',mode='w+',dtype='u1',shape=(10,600,2,2,11))
    draws=np.lib.format.open_memmap(out/'draws.npy',mode='w+',dtype='<f8',shape=(6760,10000))
    indices={};source_by_model={}
    for i,mid in enumerate(core.NATURAL_MODELS):
        local_indices=read(workers/f'model-{i:02d}-indices.json');indices[mid]={idx:j for j,idx in enumerate(local_indices)}
        source_by_model[mid]={'samples':np.load(workers/f'model-{i:02d}-samples.npy',mmap_mode='r'),'den':np.load(workers/f'model-{i:02d}-denominators.npy',mmap_mode='r'),'draws':np.load(workers/f'model-{i:02d}-draws.npy',mmap_mode='r')}
        counts[i]=np.load(workers/f'model-{i:02d}-counts.npy',mmap_mode='r');preds[i]=np.load(workers/f'model-{i:02d}-predictions.npy',mmap_mode='r')
    lookup={(k['model'],signature(k)):k['key_index'] for k in keys if k['family']!='classification'}
    with (out/'statistics.jsonl').open('x',encoding='utf8') as stream:
        for k in keys:
            idx=k['key_index'];source_models=seeds(k['model']);point_counts=None;refs=None
            if k['family']!='classification':
                ns=[];ds=[];weighted=[]
                for mid in source_models:
                    original=lookup[(mid,signature(k))];j=indices[mid][original];src=source_by_model[mid]
                    ns.append(np.asarray(src['samples'][j]));ds.append(int(src['den'][j]));weighted.append(np.asarray(src['draws'][j]))
                if len(set(ds))!=1:raise ValueError('mean3 denominator mismatch')
                sample=np.mean(np.stack(ns),axis=0,dtype=np.float64);values=np.mean(np.stack(weighted),axis=0,dtype=np.float64)
                samples[idx]=sample;dens[idx]=ds[0]
            else:
                li=core.LAYERS.index(k['layer']);ci=core.condition(k['kind'],k['dose'],k['sign']);si=core.STRATA.index(k['stratum']);per=[];refs=[];point_counts=[]
                for mid in source_models:
                    mi=core.NATURAL_MODELS.index(mid);c=np.asarray(counts[mi,li,ci,si]);n=np.asarray(counts[mi,li,0,si]);per.append(core.rate(c,k['metric'],n if k['metric']=='BER_difference' else None))
                    refs.append({'file':'classification-counts.npy','model_id':mid,'condition':[mi,li,ci,si],'natural':[mi,li,0,si] if k['metric']=='BER_difference' else None,'draw_axis':'0=point;1..10000=draws'})
                    point_counts.append({'model_id':mid,'condition':c[0].tolist(),'natural':n[0].tolist() if k['metric']=='BER_difference' else None})
                values=np.mean(np.stack(per),axis=0,dtype=np.float64)
            if values.shape!=(10001,) or not np.isfinite(values).all():raise ValueError('incomplete statistics '+k['key_id'])
            draws[idx]=values[1:];p=.00625 if k['ci_level']==.9875 else .025;low=core.percentile(values[1:],p);high=core.percentile(values[1:],1-p);point=float(values[0]);boundary=min(abs(point),abs(low),abs(high))<=1e-8
            row={'key_index':idx,'key_id':k['key_id'],'key':k,'point':point,'draws_ref':{'file':'draws.npy','index':[idx]},'ci_low':low,'ci_high':high,'ci_level':k['ci_level'],'point_counts':point_counts,'bootstrap_counts_ref':refs,'valid_draw_count':10000,'na_status':'ok','numeric_boundary_flag':boundary}
            stream.write(json.dumps(row,ensure_ascii=False,allow_nan=False)+'\n')
    for x in (samples,dens,counts,preds,draws):x.flush()
    files=[]
    names=['preexecution-lock.json','labels.npy','continuous-samples.npy','continuous-denominators.npy','classification-counts.npy','predictions.npy','draws.npy','statistics.jsonl']+[f'workers/{p.name}' for p in sorted(workers.iterdir()) if p.is_file()]
    for name in names:
        p=out/name;item={'path':name,'bytes':p.stat().st_size,'sha256':sha(p)}
        if p.suffix=='.npy':a=np.load(p,mmap_mode='r');item.update(dtype=a.dtype.str,shape=list(a.shape))
        files.append(item)
    write(out/'result-lock.json',{'status':'pass','release_sha256':expected,'natural_lock_sha256':r['natural_lock_sha256'],'main_lock_sha256':r['main_lock_sha256'],'keys_sha256':KEY_SHA,'bootstrap_sha256':BOOT_SHA,'schema_sha256':r['schema_sha256'],'files':files,'valid_key_count':6760,'valid_draw_count':10000,'worker_reports':reports})

if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('reviewed release path and SHA required')
    main(sys.argv[1],sys.argv[2])
