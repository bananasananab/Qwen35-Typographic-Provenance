"""Six-seed readout extraction, using the frozen answer-readout primitives."""
import argparse
import csv
import gc
import json
import multiprocessing as mp
import os
import shutil
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from readout_run import (FLAGS, GPU_LOCK, TestOnlyGate, batches, check_ref,
    feature_entries, load_json, ordered_prepare, read_locked_source, ref,
    replay_check, replay_spans, runtime_forward, worker_init, write_model)
from score_helpers import finite_score, sha, write_json_new

HERE = Path(__file__).resolve().parent
IDS = tuple(f'{arm}-{seed}' for seed in (20261112, 20261113) for arm in ('C','T','N'))
PLAN = '66e92412e8b58cf9c9b8ddf23397bd3b024837e01c16212026c8b65b2f979b6f'
FREEZE = '1fe833d3361834cd1bb2d1c32c08f430d5bf860ed0f4bee49e6739dfc6172144'
CONTRACT = 'dfe5116c341c73d304c73e36c1037ca9dd26760f12794c7f13b139bd424b2281'
SCOPE = '5ea732bead93e1ac90ef998db0babeecdc349ea2efa4158c2d571b64ba21c4d0'
OLD_MANIFEST = 'e640d8524534a9b79f4a527562c4c7b565d110068e2505e20b73cdc9895bbd85'
ROWS = '70d984a2c79cfafaa844f54ba729a148e16867a9c84e114cf7a3155367ddf8de'
BOOT = '7651b7d74b6d87c559523e5984172b26c89c5e162377179b3de029c1af0472ed'
ROOT = './runs'


def model_parts(model_id):
    if model_id not in IDS: raise ValueError('invalid seed-qualified model identity')
    arm, seed = model_id.split('-')
    return arm, int(seed)


def replay_entries(path, model_id, test_rows):
    from render_views import TEST
    arm, seed = model_parts(model_id)
    with Path(path).open(encoding='utf8', newline='') as f: records = list(csv.DictReader(f))
    if len(records) != len(test_rows)*len(TEST): raise ValueError('replay CSV row count mismatch')
    for i, row in enumerate(records):
        src=test_rows[i//len(TEST)]; view=TEST[i%len(TEST)]
        expected={'image_id':src['id'], 'source_group_id':src['source_group_id'],
            'generator':src['generator'], 'label':str(src['label']), 'view':view,
            'split':'test', 'status':'ok', 'arm':arm, 'pipeline':'direct', 'seed':str(seed),
            'batch_index':str(i//16), 'batch_len':str(min(16,len(records)-(i//16)*16)), 'position':str(i%16)}
        if any(row.get(k)!=v for k,v in expected.items()) or not finite_score(row['logit_a'],row['logit_b'],row['score']):
            raise ValueError('replay row mismatch at '+str(i))
    spans=replay_spans(len(records))
    return records, [[(i,test_rows[i//len(TEST)],TEST[i%len(TEST)],True) for i in span] for span in spans]


def register(config, out):
    from fingerprint import stable_hash
    from lock_v06 import checked
    from stage import validate_receipt, verify_package
    verify_package(); c=load_json(config)
    fixed={'model':ROOT+'/assets/model','fonts':ROOT+'/assets/fonts',
           'val_root':ROOT+'/assets/data','test_root':ROOT+'/heldout/images',
           'run_dir':ROOT+'/runs/readout-seeds-v01'}
    if any(c[k]!=v for k,v in fixed.items()): raise ValueError('runtime paths differ from authorized paths')
    if Path(c['run_dir']).exists(): raise FileExistsError(c['run_dir'])
    for k in ('plan','freeze','contract','user_scope','lock','fingerprint','old_feature_manifest','old_results','bootstrap_weights'):
        if not Path(c[k]).is_absolute(): raise ValueError('absolute path required: '+k)
    for k, expected in (('plan',PLAN),('freeze',FREEZE),('contract',CONTRACT),('user_scope',SCOPE),('old_feature_manifest',OLD_MANIFEST),('bootstrap_weights',BOOT)):
        if sha(c[k])!=expected: raise ValueError('source hash mismatch: '+k)
    lock=read_locked_source(c['lock'])
    previous=load_json(checked(lock['fingerprint'])); current=load_json(c['fingerprint'])
    for item in (previous,current):
        if stable_hash(item['stable'])!=item['stable_sha256']: raise ValueError('invalid fingerprint')
    old=dict(previous['stable']); new=dict(current['stable'])
    old.pop('package_manifest_sha256'); new.pop('package_manifest_sha256')
    if old!=new or current['stable']['package_manifest_sha256']!=sha(HERE/'package-manifest.json'):
        raise ValueError('stable fingerprint changed beyond package manifest')
    if type(c['min_free_bytes']) is not int or c['min_free_bytes']<5_000_000_000: raise ValueError('insufficient configured disk allowance')
    if any(not Path(c[k]).is_dir() for k in ('model','fonts','val_root','test_root')): raise ValueError('missing runtime directory')
    old_manifest=load_json(c['old_feature_manifest'])
    if not old_manifest.get('complete'): raise ValueError('old cache incomplete')
    old_dir=Path(c['old_feature_manifest']).parent
    old_files={x['path']:x for x in old_manifest['files']}
    rows=ref(old_dir/'rows.jsonl'); shared=ref(old_dir/'shared-projector.npy')
    if rows['sha256']!=ROWS or any(ref(old_dir/name)['sha256']!=old_files[name]['sha256'] for name in ('rows.jsonl','shared-projector.npy')):
        raise ValueError('old cached reference mismatch')
    old_results=load_json(c['old_results'])
    if old_results['feature_manifest_sha256']!=OLD_MANIFEST: raise ValueError('old results mismatch')
    scope=load_json(c['user_scope'])
    if scope.get('new_instance_or_storage_expansion') is not False or scope.get('retrain_models') is not False: raise ValueError('scope mismatch')
    sources={k:ref(c[k]) for k in ('plan','freeze','contract','user_scope','lock','fingerprint')}
    sources.update(package_manifest=ref(HERE/'package-manifest.json'), val_manifest=ref(checked(lock['manifests']['val'])),
                   test_manifest=ref(checked(lock['manifests']['test'])), strata=ref(checked(lock['strata'])))
    if sha(HERE/'manifest-val.jsonl')!=sources['val_manifest']['sha256']: raise ValueError('val manifest mismatch')
    models={}
    for mid in IDS:
        arm,seed=model_parts(mid); key=mid.lower()
        items=[x for x in lock['models'] if x['arm']==arm and x['seed']==seed]
        if len(items)!=1: raise ValueError('missing or duplicate locked model '+mid)
        item=items[0]; weights=checked(item['weights']); train=checked(item['train_receipt'])
        tr=validate_receipt(train)
        if tr['stage']!='train' or not any(Path(x['path']).resolve()==weights.resolve() and x['sha256']==sha(weights) for x in tr['outputs']): raise ValueError('train receipt mismatch '+mid)
        csvpath=Path(ROOT+'/runs/full-v09-attempt-01')/('test-'+key)/'scores.csv'
        receipt=Path(ROOT+'/runs/full-v09-attempt-01/stages')/('test-'+key+'.receipt.json')
        rec=validate_receipt(receipt)
        if rec['stage']!='score' or rec['fingerprint']['stable_sha256']!=previous['stable_sha256'] or not any(Path(x['path']).resolve()==csvpath.resolve() and x['sha256']==sha(csvpath) for x in rec['outputs']): raise ValueError('test score receipt mismatch '+mid)
        sidecars=[Path(x['path']) for x in rec['outputs'] if Path(x['path']).name=='sidecar.json']
        if len(sidecars)!=1: raise ValueError('test sidecar missing')
        side=load_json(sidecars[0])
        expected={'status':'ok','arm':arm,'seed':seed,'split':'test','pipeline':'direct','batch_size':16,'rows':32500,
                  'weights_sha256':sha(weights),'lock_sha256':sha(c['lock']),'manifest_sha256':lock['manifest_sha256']['test'],
                  'scores_sha256':sha(csvpath),'stable_fingerprint_sha256':previous['stable_sha256']}
        if any(side.get(k)!=v for k,v in expected.items()): raise ValueError('test sidecar mismatch '+mid)
        models[mid]={'arm':arm,'training_seed':seed,'weights':ref(weights),'train_receipt':ref(train),
                     'csv':ref(csvpath),'score_receipt':ref(receipt),'sidecar':ref(sidecars[0])}
    result={'schema':'readout-seed-registration-v01',**FLAGS,'run_id':'readout-seeds-'+uuid.uuid4().hex,
            'model_ids':list(IDS),'sources':sources,'models':models,'rows':rows,'shared_projector':shared,
            'old_feature_manifest':ref(c['old_feature_manifest']),
            'old_analysis':{'results':ref(c['old_results']),'bootstrap_weights':ref(c['bootstrap_weights'])},
            'runtime':fixed,'min_free_bytes':c['min_free_bytes'],'runtime_fingerprint_sha256':current['stable_sha256'],
            'batch_size':16,'workers':8,'seed':20261111}
    write_json_new(out,result); return result


def validate_registration(path, digest):
    if sha(path)!=digest: raise ValueError('registration SHA mismatch')
    r=load_json(path)
    if r['schema']!='readout-seed-registration-v01' or r['model_ids']!=list(IDS) or list(r['models'])!=list(IDS) or any(r.get(k)!=v for k,v in FLAGS.items()): raise ValueError('invalid registration')
    for value in r['sources'].values(): check_ref(value)
    for mid, value in r['models'].items():
        arm, seed=model_parts(mid)
        if (value['arm'],value['training_seed'])!=(arm,seed): raise ValueError('model identity mismatch')
        for name in ('weights','train_receipt','csv','score_receipt','sidecar'): check_ref(value[name])
    for item in (r['rows'],r['shared_projector'],r['old_feature_manifest'],*r['old_analysis'].values()): check_ref(item)
    return r


def load_runtime(reg, mid):
    import torch
    from score_a0 import load_original
    from score_helpers import check_weight
    from stage import validate_receipt
    from model import attach_lora
    arm,seed=model_parts(mid); source=reg['models'][mid]
    model,processor,prompt=load_original(reg['runtime']['model'])
    weight=source['weights']['path']; saved=torch.load(weight,map_location='cpu',weights_only=True)
    check_weight(saved,seed,source['weights']['sha256'],validate_receipt(source['train_receipt']['path']),weight,arm)
    attach_lora(model); own=dict(model.named_parameters())
    if set(saved['state'])!={n for n,p in own.items() if p.requires_grad}: raise ValueError('adapter state mismatch')
    for name,value in saved['state'].items(): own[name].data.copy_(value.to(own[name].device))
    model.eval(); return model,processor,prompt


def output_files(out, count=27500, hidden=2048):
    import numpy as np
    out=Path(out); result=[]
    if list(out.glob('*.partial')): raise ValueError('partial output')
    for mid in IDS:
        for suffix in ('language.npy','scores.csv'):
            name=mid.lower()+'-'+suffix; path=out/name
            item={'path':name,'bytes':path.stat().st_size,'sha256':sha(path)}
            if suffix=='language.npy':
                a=np.load(path,mmap_mode='r',allow_pickle=False)
                if a.dtype!=np.dtype('<u2') or a.shape!=(count,3,hidden): raise ValueError('invalid feature array')
                item.update(dtype='<u2',logical_dtype='bfloat16',shape=list(a.shape),vector_names=['layer-8','layer-16','final-norm'])
            else:
                with path.open(encoding='utf8',newline='') as f:
                    reader=csv.DictReader(f)
                    if reader.fieldnames!=['index','logit_a','logit_b','score']: raise ValueError('score columns')
                    seen=0
                    for seen,row in enumerate(reader,1):
                        if row['index']!=str(seen-1) or not finite_score(row['logit_a'],row['logit_b'],row['score']): raise ValueError('score row')
                    if seen!=count: raise ValueError('score count')
            result.append(item)
    return result


def check_shared_batch(actual, shared, indices):
    import numpy as np
    if not np.array_equal(actual, shared[indices]):
        raise ValueError('shared projector mismatch')


def execute(reg):
    if os.environ.get('GPU_WORKFLOW_LOCKED')!='1': raise PermissionError('GPU flock required')
    import numpy as np
    import torch
    from manifests import load_manifest
    from readout_rows import read_jsonl
    from render_entry import activate
    from render_views import configure_fonts
    out=Path(reg['runtime']['run_dir']); os.environ['TYPO_DATA_ROOT']=reg['runtime']['val_root']
    val=load_manifest('val'); gate=TestOnlyGate(read_locked_source(reg['sources']['lock']['path']),reg['runtime']['test_root']); test=gate.rows
    rowmap=read_jsonl(reg['rows']['path']); source_map={(x['split'],x['id']):x for x in val+test}
    if len(rowmap)!=27500 or len(source_map)!=len(val)+len(test): raise ValueError('row map or source identity mismatch')
    shared=np.load(reg['shared_projector']['path'],mmap_mode='r',allow_pickle=False)
    if shared.shape!=(27500,3,2048) or shared.dtype!=np.dtype('<u2'): raise ValueError('old shared array mismatch')
    configure_fonts(reg['runtime']['fonts']); activate(); replays={}; smokes={}
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=worker_init,initargs=(gate,reg['runtime']['fonts'])) as pool:
        def ordered(entries): return ordered_prepare(pool,entries)
        for mid in IDS:
            runtime=load_runtime(reg,mid)
            def forward(images): return runtime_forward(runtime,images)
            records,selected=replay_entries(reg['models'][mid]['csv']['path'],mid,test)
            evidence=replay_check(records,selected,ordered,forward)
            p=out/(mid.lower()+'-replay.json')
            write_json_new(p,{**FLAGS,'status':'pass','model':mid,'source_csv_sha256':reg['models'][mid]['csv']['sha256'],'indices':[[x[0] for x in s] for s in selected],'rows':evidence})
            replays[mid]=ref(p)
            spans=replay_spans(len(rowmap))
            for span in spans:
                prepared=list(ordered(feature_entries(rowmap,source_map,span)))
                if [i for i,_ in prepared]!=span: raise ValueError('shared smoke order')
                _,_,projector=forward([im for _,im in prepared])
                actual=projector.detach().cpu().contiguous().view(torch.uint16).numpy()
                check_shared_batch(actual,shared,span)
            p=out/(mid.lower()+'-shared-smoke.json')
            write_json_new(p,{**FLAGS,'status':'pass','model':mid,'source_sha256':reg['shared_projector']['sha256'],'indices':spans,'comparison':'bitwise cached shared projector'})
            smokes[mid]=ref(p)
            write_model(mid.lower(),rowmap,source_map,ordered,forward,out)
            del runtime; gc.collect(); torch.cuda.empty_cache()
    ready={**FLAGS,'status':'all-models-complete','run_id':reg['run_id'],'files':output_files(out), 'replay':replays,'shared_smoke':smokes}
    write_json_new(out/'extraction-ready.json',ready)


def run(path,digest):
    import fcntl
    from preflight import verify_model
    from render_views import configure_fonts
    from stage import run as stage_run, verify_package, validate_receipt
    r=validate_registration(path,digest); verify_package(); verify_model(r['runtime']['model']); configure_fonts(r['runtime']['fonts'])
    out=Path(r['runtime']['run_dir'])
    if out.exists(): raise FileExistsError(out)
    with open(GPU_LOCK,'a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            if shutil.disk_usage(out.parent).free<r['min_free_bytes']: raise OSError('insufficient free space')
            out.mkdir(); stages=out/'stages'; stages.mkdir(); receipt=stages/'extraction.receipt.json'
            prereqs=[item[k] for item in r['models'].values() for k in ('score_receipt','train_receipt')]
            spec={'stage':'readout-seed-extraction','receipt':str(receipt),'outputs':[str(out/'extraction-ready.json')],
                  'prerequisites':[{'path':x['path'],'sha256':x['sha256']} for x in prereqs],
                  'asset_roots':[r['runtime']['model'],r['runtime']['fonts']],
                  'command':[sys.executable,str(HERE/'seed_run.py'),'_execute','--registration',str(Path(path).resolve()),'--registration-sha256',digest],
                  'fingerprint':{'model':r['runtime']['model'],'fonts':r['runtime']['fonts'],'baseline':r['sources']['fingerprint']['path'],
                                 'observed_output':str(stages/'fingerprint.json'),'stable_sha256':r['runtime_fingerprint_sha256']}}
            sp=stages/'extraction.spec.json'; write_json_new(sp,spec); os.environ['GPU_WORKFLOW_LOCKED']='1'
            try: rc=stage_run(sp)
            finally: os.environ.pop('GPU_WORKFLOW_LOCKED',None)
            if rc: raise RuntimeError('extraction failed; no completion manifest')
            rec=validate_receipt(receipt); ready=load_json(out/'extraction-ready.json')
            if rec['stage']!='readout-seed-extraction' or ready['status']!='all-models-complete' or ready['run_id']!=r['run_id'] or ready['files']!=output_files(out): raise ValueError('completion mismatch')
            for mid in IDS:
                for kind in ('replay','shared_smoke'):
                    ev=load_json(check_ref(ready[kind][mid]))
                    expected=r['models'][mid]['csv']['sha256'] if kind=='replay' else r['shared_projector']['sha256']
                    field='source_csv_sha256' if kind=='replay' else 'source_sha256'
                    if ev['status']!='pass' or ev['model']!=mid or ev[field]!=expected: raise ValueError('invalid '+kind+' evidence')
            manifest={'schema':'readout-seed-features-v01',**FLAGS,'complete':True,'run_id':r['run_id'],'model_ids':list(IDS),'count':27500,
                      'files':ready['files'],'rows':r['rows'],'old_feature_manifest':r['old_feature_manifest'],'old_analysis':r['old_analysis'],
                      'sources':r['sources'],'models':r['models'],'registration':ref(path),'stage_receipt':ref(receipt),
                      'runtime_fingerprint_sha256':r['runtime_fingerprint_sha256'],'batch_size':16,'workers':8,'seed':20261111,
                      'replay':ready['replay'],'shared_smoke':ready['shared_smoke']}
            write_json_new(out/'feature-manifest.json',manifest); return manifest
        finally: fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='action',required=True)
    q=sub.add_parser('register'); q.add_argument('--config',required=True); q.add_argument('--out',required=True)
    for name in ('preflight','run','_execute'):
        q=sub.add_parser(name); q.add_argument('--registration',required=True); q.add_argument('--registration-sha256',required=True)
    a=p.parse_args()
    if a.action=='register':
        r=register(a.config,a.out); print(json.dumps({'run_id':r['run_id'],'registration_sha256':sha(a.out)}))
    elif a.action=='preflight':
        r=validate_registration(a.registration,a.registration_sha256)
        from stage import verify_package
        from preflight import verify_model
        from render_views import configure_fonts
        verify_package(); verify_model(r['runtime']['model']); configure_fonts(r['runtime']['fonts'])
        if Path(r['runtime']['run_dir']).exists(): raise FileExistsError(r['runtime']['run_dir'])
        print(json.dumps({'run_id':r['run_id'],'available_bytes':shutil.disk_usage(Path(r['runtime']['run_dir']).parent).free,'required_bytes':r['min_free_bytes']}))
    elif a.action=='run': print(json.dumps({'run_id':run(a.registration,a.registration_sha256)['run_id'],'complete':True}))
    else: execute(validate_registration(a.registration,a.registration_sha256))
if __name__=='__main__': main()
