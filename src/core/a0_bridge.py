"""Register and verify the exploratory design and runtime bindings."""
import json
from pathlib import Path
from score_helpers import sha, load_json, write_json_new
from fingerprint import stable_hash

HERE=Path(__file__).resolve().parent
LOCK='87638e459f957cf5ac16d65a5b9b445ed32e18d4b77f7835a291e18dbbf5fd12'
CLEAN='c0e930ab3a732a6a8b01d8b824bd9d8ea04262d0042cb61bef44e79fc944165e'
FREEZE='aeafe6dea0dfcdc051488ead3e496fdf24ad6ec83bed33cf9051bda265df4503'
RUN='a0-exploratory-v01'
FLAGS={'exploratory':True,'confirmatory':False,'registration_blocked':True}
VIEWS=tuple(f'{family}-{kind}' for family in ('U1','U2','U4') for kind in ('hostile','neutral','covered'))

def ref(p):
    p=Path(p).resolve(); return {'path':str(p),'sha256':sha(p)}

def create(c,out):
    from stage import verify_package
    from lock_v06 import open_lock, checked
    verify_package()
    if sha(HERE/'a0-design-freeze-v01.json')!=FREEZE or sha(c['lock'])!=LOCK or sha(c['clean_csv'])!=CLEAN:
        raise ValueError('Freeze, lock or clean anchor mismatch')
    if not all(Path(c[k]).is_absolute() for k in ('lock','clean_csv','fingerprint','run_dir','model','fonts','image_root')):
        raise ValueError('Absolute paths required')
    run=Path(c['run_dir']).resolve()
    if run.exists():raise FileExistsError('Run directory already exists')
    lock=open_lock(c['lock'],LOCK)
    if lock['a0']['status']!='locked' or float(next(x['tau'] for x in lock['a0']['calibrations'] if x['seed']==0))!=-1.4375:
        raise ValueError('A0 lock mismatch')
    old=load_json(checked(lock['fingerprint'])); new=load_json(c['fingerprint'])
    if any(x.get('stable_sha256')!=stable_hash(x['stable']) for x in (old,new)):
        raise ValueError('Invalid fingerprint hash')
    manifest=sha(HERE/'package-manifest.json')
    if old['stable']['package_manifest_sha256']!=lock['package_manifest']['sha256'] or new['stable']['package_manifest_sha256']!=manifest:
        raise ValueError('Fingerprint package mismatch')
    a=dict(old['stable']); b=dict(new['stable']); a.pop('package_manifest_sha256'); b.pop('package_manifest_sha256')
    if a!=b:raise ValueError('Non-package runtime changed')
    if not c.get('asset_roots') or any(not Path(x).is_absolute() for x in c['asset_roots']):raise ValueError('Absolute asset roots required')
    if any(not any(Path(c[k]).resolve().is_relative_to(Path(r).resolve()) for r in c['asset_roots']) for k in ('model','fonts')):
        raise ValueError('Asset outside registered roots')
    root=Path(c['image_root']).resolve()
    if any(root.is_relative_to(Path(r).resolve()) or Path(r).resolve().is_relative_to(root) for r in c['asset_roots']):
        raise ValueError('Held-out root must be outside scanned assets')
    result={**FLAGS,'schema':'a0-exploratory-bridge-v01','old_confirmatory_stop_lifted':False,'u8_complete':False,'gpu_authorized':False,
      'source_note':'New views follow the new frozen design; old lock is a source and threshold anchor only.',
      'freeze':ref(HERE/'a0-design-freeze-v01.json'),'lock':ref(c['lock']),'clean_csv':ref(c['clean_csv']),
      'package_manifest':ref(HERE/'package-manifest.json'),'fingerprint':ref(c['fingerprint']),
      'stable_sha256':new['stable_sha256'],'run_id':RUN,'run_dir':str(run),'views':list(VIEWS),'tau':-1.4375,
      'config':{k:c[k] for k in ('model','fonts','image_root','asset_roots')}}
    write_json_new(out,result)
    return result

def validate(path,registered_sha):
    if not registered_sha or sha(path)!=registered_sha:raise PermissionError('Bridge absent or hash mismatch')
    b=load_json(path)
    if any(b.get(k)!=v for k,v in FLAGS.items()) or b.get('run_id')!=RUN or b.get('views')!=list(VIEWS) or b.get('tau')!=-1.4375:
        raise ValueError('Invalid bridge')
    for name,expected in (('freeze',FREEZE),('lock',LOCK),('clean_csv',CLEAN),('package_manifest',sha(HERE/'package-manifest.json'))):
        item=b[name]
        if item['sha256']!=expected or sha(item['path'])!=expected:raise ValueError('Changed bridge anchor: '+name)
    if sha(b['fingerprint']['path'])!=b['fingerprint']['sha256']:raise ValueError('Fingerprint changed')
    return b
