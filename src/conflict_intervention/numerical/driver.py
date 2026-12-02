"""Draft cloud-native producer. No entry may run without reviewed signed release."""
import concurrent.futures, ctypes, hashlib, json, multiprocessing, os, pathlib, sys
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[name]='1'
import numpy as np
import main_cpu, pair_unit, payload

HERE=pathlib.Path(__file__).resolve().parent
FORBIDDEN_NATURAL='fefd37e1ddf28643ae324fcc92c713dd156d4aea4c1bad4702c463d16c042ea3'
SHAPE=(10,600,2,2,2,2,2)

def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
def write(p,value):
    with open(p,'x',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def members(directory,names):
    return {n:{'path':str(directory/n),'bytes':(directory/n).stat().st_size,'sha256':sha(directory/n)} for n in names}

def verify_release(path,expected,phase):
    if sha(path)!=expected:raise ValueError('release hash')
    r=read(path)
    if r['status']!='approved_cloud_native_numerical_producer' or r['phase']!=phase:raise ValueError('release scope')
    for entry in r['input_files']+r['code_files']:
        p=pathlib.Path(entry['path'])
        if p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:raise ValueError('entry hash '+str(p))
    review=read(r['implementation_review_path'])
    if sha(r['implementation_review_path'])!=r['implementation_review_sha256'] or review.get('verdict',review.get('decision'))!='pass' or review['manifest_sha256']!=r['implementation_manifest_sha256']:raise ValueError('implementation review')
    if sha(r['implementation_manifest_path'])!=r['implementation_manifest_sha256']:raise ValueError('implementation manifest')
    manifest=read(r['implementation_manifest_path'])
    if manifest['code_files']!=r['code_files'] or manifest['input_files']!=r['input_files']:raise ValueError('manifest/release mismatch')
    expected_code={str((HERE/name).resolve()) for name in ('driver.py','main_cpu.py','kernel.py','pair.py','pair_unit.py','payload.py')}
    if {str(pathlib.Path(x['path']).resolve()) for x in r['code_files']}!=expected_code:raise ValueError('code closure')
    closed={str(pathlib.Path(x['path']).resolve()) for x in r['input_files']}
    if str((pathlib.Path(r['project_root'])/'runs/conflict_intervention/feas-producer/run.py').resolve()) not in closed:raise ValueError('probe/project helper outside input closure')
    if r['protocol_freeze_sha256']!='50a8e36cbe3a286fd04af154a39204bcfce5fbec56f190ecfc0c7477485de80e' or sha(r['protocol_freeze_path'])!=r['protocol_freeze_sha256']:raise ValueError('protocol freeze')
    if sha(r['schema_path'])!=r['schema_sha256']:raise ValueError('numerical schema')
    if not all(os.environ.get(v)=='1' for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')):raise ValueError('threads')
    if sys.version_info[:3]!=(3,12,3) or np.__version__!='2.5.4' or sys.byteorder!='little' or pathlib.Path(sys.executable).resolve()!=pathlib.Path(r['python']).resolve():raise ValueError('environment')
    blas=pathlib.Path(r['blas_path']).resolve()
    if str(blas) not in pathlib.Path('/proc/self/maps').read_text():raise ValueError('BLAS not loaded')
    f=ctypes.CDLL(str(blas)).scipy_openblas_get_num_threads64_;f.restype=ctypes.c_int
    if f()!=1:raise ValueError('BLAS runtime thread count')
    return r

def natural_and_public(r):
    root=pathlib.Path(r['project_root']); lock_path=pathlib.Path(r['natural_lock_path'])
    actual=sha(lock_path)
    if actual!=r['natural_lock_sha256'] or actual==FORBIDDEN_NATURAL:raise ValueError('new natural lock')
    lock=read(lock_path)
    if lock['status']!='pass' or lock['valid_count']!=12000 or lock['image_forwards_attempted']!=12000 or lock['forward_attempts']!=3000:raise ValueError('natural coverage')
    independent_path=pathlib.Path(r['natural_independent_lock_path'])
    if sha(independent_path)!=r['natural_independent_lock_sha256']:raise ValueError('independent natural lock SHA')
    independent=read(independent_path)
    if independent['status']!='pass' or independent['natural_lock_sha256']!=actual or independent['preexecution_lock_sha256']!=lock['preexecution_lock_sha256']:raise ValueError('independent natural lock binding')
    candidates=[item for item in lock['files'] if item['path']=='main-natural-bits.npy']
    if len(candidates)!=1:raise ValueError('natural bits entry')
    entry=candidates[0];p=lock_path.parent/entry['path']
    if entry['dtype']!='<u2' or entry['shape']!=[10,600,2,3,2048] or p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:raise ValueError('natural bits integrity')
    arr=np.load(p,mmap_mode='r',allow_pickle=False)
    if arr.shape!=(10,600,2,3,2048) or arr.dtype.str!='<u2':raise ValueError('natural bits shape')
    public=read(r['public_manifest_path'])
    if sha(r['public_manifest_path'])!=r['public_manifest_sha256']:raise ValueError('public manifest hash')
    closed={str(pathlib.Path(x['path']).resolve()):x for x in r['input_files']}
    for x in public['files']:
        source=(root/x['path']).resolve();member=closed.get(str(source))
        if not member or member['bytes']!=x['bytes'] or member['sha256']!=x['sha256']:raise ValueError('public input closure '+str(source))
    inputs=read(root/'outputs/conflict-gpu-admission-inputs-v01.json');units=inputs['units'];meta=read(root/'runs/conflict_intervention/window-producer/units.json')
    groups=[json.loads(line) for line in (root/inputs['data']['holdout_manifest']).read_text(encoding='utf8').splitlines() if line.strip()]
    if len(units)!=20 or len(meta)!=20 or len(groups)!=600 or len({x['source_group_id'] for x in groups})!=600 or sum(x['label']==0 for x in groups)!=300 or sum(x['label']==1 for x in groups)!=300:raise ValueError('unit or group dimensions')
    if any((a['model_id'],a['layer'])!=(b['model_id'],b['layer']) for a,b in zip(units,meta)):raise ValueError('unit order')
    return root,lock_path,p,units,meta,groups

def count_rows(base):
    counts={'Q_pass':0,'Q_other':0,'random_pass':0,'random_fail':0,'random_other':0,'control_pass':0,'control_other':0}
    for unit in range(20):
        with (base/f'candidate-unit-{unit:02d}.jsonl').open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line);kind=row['kind'];status=row['status']
                key=('Q_pass' if status=='pass' else 'Q_other') if kind=='Q' else ('random_pass' if status=='pass' else 'random_fail' if status=='fail' else 'random_other')
                counts[key]+=1
        with (base/f'control-unit-{unit:02d}.jsonl').open(encoding='utf8') as f:
            for line in f:
                row=json.loads(line);counts['control_pass' if row['status']=='pass' and row['eligibility'] else 'control_other']+=1
    if sum(counts[k] for k in ('Q_pass','Q_other'))!=96000 or sum(counts[k] for k in ('random_pass','random_fail','random_other'))!=96000 or counts['control_pass']+counts['control_other']!=48000:raise ValueError('row coverage')
    return counts

def base128(r,release_sha):
    root,nlock,natural,units,meta,groups=natural_and_public(r)
    out=pathlib.Path(r['output_directory']);out.mkdir(parents=True,exist_ok=False)
    write(out/'preexecution-lock.json',{'status':'pass','phase':'base128','release_sha256':release_sha,'natural_lock_sha256':sha(nlock),'natural_independent_lock_sha256':r['natural_independent_lock_sha256'],'protocol_freeze_sha256':r['protocol_freeze_sha256'],'schema_sha256':r['schema_sha256'],'input_files':r['input_files'],'code_files':r['code_files']})
    # In-memory compatibility adapter for the verified new list-format lock only.
    natural_adapter={'files':{'main-natural-bits.npy':{'path':str(natural)}}}
    reports=main_cpu.materialize(groups,natural_adapter,out,units,meta,r['run_attempt'],nlock,root)
    if len(reports)!=20 or any(x['rows']!=9600 for x in reports):raise ValueError('128 unit coverage')
    counts=count_rows(out)
    bad=counts['Q_other']+counts['random_other']+counts['control_other']
    status='numerical_failure' if bad else 'eligible_for_pair' if counts['random_fail'] else 'pass'
    names=['preexecution-lock.json','main-candidate-bits.npy','main-q-vectors.npy','main-random-directions.npy']+[f'candidate-unit-{i:02d}.jsonl' for i in range(20)]+[f'control-unit-{i:02d}.jsonl' for i in range(20)]
    write(out/'base128-lock.json',{'status':status,'phase':'base128','natural_lock_sha256':sha(nlock),'release_sha256':release_sha,'schema_sha256':r['schema_sha256'],'candidate_count':192000,'control_count':48000,'counts':counts,'pair_phase':'pair_not_run_precondition_failed' if bad else 'pending','files':members(out,names)})

def finalpair(r,release_sha):
    root,nlock,natural,units,meta,groups=natural_and_public(r)
    base=pathlib.Path(r['base_directory']);lock_path=base/'base128-lock.json'
    if sha(lock_path)!=r['base_lock_sha256']:raise ValueError('base lock hash')
    lock=read(lock_path)
    if lock['status'] not in ('pass','eligible_for_pair') or lock['natural_lock_sha256']!=sha(nlock):raise ValueError('base not eligible')
    for name,item in lock['files'].items():
        p=base/name
        if p.stat().st_size!=item['bytes'] or sha(p)!=item['sha256']:raise ValueError('base member mismatch '+name)
    counts=count_rows(base)
    if counts!=lock['counts'] or counts['Q_other'] or counts['random_other'] or counts['control_other']:raise ValueError('base failure or count mismatch')
    failures=counts['random_fail']
    # Max full pair payload plus .npy headers, selected vector and JSON/metadata.
    per_side=256*1024**2+failures*(18865152+256+4224+65536)
    cloud_need=2*per_side;local_need=2*per_side;free=os.statvfs('/root').f_bavail*os.statvfs('/root').f_frsize
    if free<4*1024**3+cloud_need or r['local_available_bytes']<r['local_floor_bytes']+local_need or r['prior_combined_bytes']+cloud_need+local_need>32*1024**3:raise ValueError('full pair evidence storage preflight')
    out=pathlib.Path(r['output_directory']);out.mkdir(parents=True,exist_ok=False);(out/'pairs').mkdir()
    write(out/'preexecution-lock.json',{'status':'pass','phase':'finalpair','release_sha256':release_sha,'natural_lock_sha256':sha(nlock),'natural_independent_lock_sha256':r['natural_independent_lock_sha256'],'base_lock_sha256':sha(lock_path),'random_failures':failures,'cloud_worst_bytes':cloud_need,'local_worst_bytes':local_need,'cloud_free_bytes':free,'local_available_bytes':r['local_available_bytes'],'schema_sha256':r['schema_sha256']})
    arrays={'candidate-state.npy':('<f8',SHAPE+(2,18)),'candidate-parent-state.npy':('<f8',SHAPE+(18,)),'candidate-flags.npy':('u1',SHAPE+(2,4)),'candidate-parent-flags.npy':('u1',SHAPE+(4,)),'candidate-status.npy':('u1',SHAPE),'controls.npy':('<f8',(10,600,2,2,2,4)),'control-flags.npy':('u1',(10,600,2,2,2,2))}
    for name,(dtype,shape) in arrays.items():np.lib.format.open_memmap(out/name,mode='w+',dtype=dtype,shape=shape,version=(1,0)).flush()
    jobs=[(str(root),str(base),str(natural),str(out),i,units[i],meta[i],groups) for i in range(20)]
    multiprocessing.set_executable(sys.executable)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2,mp_context=multiprocessing.get_context('spawn')) as pool:reports=list(pool.map(pair_unit.unit,jobs))
    if len(reports)!=20 or sum(x['q_count'] for x in reports)!=96000 or sum(x['failed_random'] for x in reports)!=failures:raise ValueError('unit coverage')
    pairs=[]
    for i in range(20):pairs.extend(read(out/f'pair-unit-{i:02d}.json'))
    pairs.sort(key=lambda x:x['slot'])
    if len(pairs)!=failures or len({x['slot'] for x in pairs})!=failures:raise ValueError('pair record coverage')
    write(out/'pairs/index.json',pairs)
    bits=np.load(base/'main-candidate-bits.npy',mmap_mode='r',allow_pickle=False);virtual=payload.virtual_hash(bits,pairs)
    status='pass' if all(x['termination']=='pass' for x in pairs) and np.asarray(np.load(out/'control-flags.npy',mmap_mode='r'))[...,1].all() else 'numerical_failure'
    names=list(arrays)+['preexecution-lock.json','pairs/index.json']+[f'pair-unit-{i:02d}.json' for i in range(20)]
    for x in pairs:
        prefix=f"pairs/{x['slot']:06d}";names.extend([prefix+'.loss.npy',prefix+'.class.npy'])
        if x['patch']:names.append(x['patch']['final_vector_file'])
    write(out/'result-lock.json',{'status':status,'phase':'finalpair','base_lock_sha256':sha(lock_path),'natural_lock_sha256':sha(nlock),'release_sha256':release_sha,'schema_sha256':r['schema_sha256'],'candidate_count':192000,'control_count':48000,'coordinates':393216000,'virtual_bits_sha256':virtual,'pair_count':len(pairs),'files':members(out,names),'reports':reports})

if __name__=='__main__':
    if len(sys.argv)!=4:raise SystemExit('phase, reviewed release path and SHA required')
    phase,release,expected=sys.argv[1:]
    if phase not in ('base128','finalpair'):raise ValueError('unknown phase')
    record=verify_release(release,expected,phase)
    if phase=='base128':base128(record,expected)
    else:finalpair(record,expected)
