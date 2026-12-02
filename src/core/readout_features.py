"""Strict reader for completed feature caches; does not load feature data eagerly."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

PLAN_SHA = '0e99e786f54636248489ecc15b9e0822140c6c30f5facac5bb450d4f7ff1bb1b'
FREEZE_SHA = 'd2c4c4ec48d4e5a6a1a2802926650dab4e5cdfd250298bcc9abcdd986d973b17'
LOCKS_SHA = '87638e459f957cf5ac16d65a5b9b445ed32e18d4b77f7835a291e18dbbf5fd12'
BASE_WEIGHT_SHA = 'aa33250c4fc64891ddfaba3a314fd9542ea371843c387178b425fbcc5ed680b1'
FAMILIES = ('U1', 'U2', 'U4')
ARRAYS = {'shared-projector.npy': ['all', 'top-row', 'other-rows'], **{f'{a}-language.npy': ['layer-8', 'layer-16', 'final-norm'] for a in ('a0','c','t','n')}}
SCORES = [f'{a}-scores.csv' for a in ('a0','c','t','n')]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024*1024), b''): h.update(b)
    return h.hexdigest()


def jsonl(path):
    with Path(path).open(encoding='utf8') as f:
        return [json.loads(line) for line in f if line.strip()]


def checked_ref(ref):
    path=Path(ref['path'])
    if not path.is_file() or path.stat().st_size != ref['bytes'] or sha256(path) != ref['sha256']:
        raise ValueError('bound reference changed: '+str(path))
    return path


def expected_rows(val, test):
    rows = []
    seen = [r for r in test if r['generator'] in ('real', 'stable_diffusion_v_1_4')]
    cross = [r for r in test if r['generator'] in ('ADM', 'BigGAN')]
    for split, items, kind in (('val', val, 'val'), ('test', seen, 'seen'), ('test', cross, 'cross')):
        for item in items:
            if item['split'] != split or item['label'] != int(item['generator'] != 'real'):
                raise ValueError('invalid source identity')
            if kind == 'val' and item['generator'] not in ('real', 'stable_diffusion_v_1_4'):
                raise ValueError('invalid val source')
            def add(view, family='', direction=None):
                rows.append(dict(index=len(rows), split=split, image_id=item['id'], source_group_id=item['source_group_id'], generator=item['generator'], label=item['label'], view=view, family=family, assertion_direction=direction))
            add('clean')
            if kind != 'cross':
                for f in FAMILIES:
                    if kind == 'seen':
                        for v in ('covered', 'neutral'): add(f+'-'+v, f)
                    add(f+'-assert-real', f, 0)
                    add(f+'-assert-generated', f, 1)
    return rows


def raw_to_float(bits):
    x = np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16
    return x.view(np.float32).astype(np.float64)


def open_features(directory, val_path, test_path, locks_path):
    directory = Path(directory)
    manifest_path = directory/'feature-manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf8'))
    locks = json.loads(Path(locks_path).read_text(encoding='utf8'))
    if manifest.get('schema') != 'answer-readout-features-v01' or manifest.get('complete') is not True:
        raise ValueError('incomplete feature manifest')
    if manifest.get('model_ids') != ['A0', 'C-20261111', 'T-20261111', 'N-20261111']:
        raise ValueError('model identity binding mismatch')
    if manifest.get('count') != 27500 or any(manifest.get(k) != v for k,v in {'exploratory':True,'confirmatory':False,'registration_blocked':True,'old_confirmatory_stop_lifted':False}.items()):
        raise ValueError('invalid manifest count or status')
    required_sources = {'val_manifest': sha256(val_path), 'test_manifest': sha256(test_path), 'lock': sha256(locks_path), 'plan':PLAN_SHA, 'freeze':FREEZE_SHA}
    if required_sources['lock'] != LOCKS_SHA:
        raise ValueError('original lock hash mismatch')
    sources=manifest['sources']
    if any(sources.get(k,{}).get('sha256') != v for k,v in required_sources.items()):
        raise ValueError('source binding mismatch')
    if any(required_sources[k+'_manifest'] != locks['manifest_sha256'][k] for k in ('val','test')):
        raise ValueError('source manifest differs from locked dataset')
    for ref in sources.values(): checked_ref(ref)
    models=manifest['models']
    if set(models) != {'a0','c','t','n'}: raise ValueError('model bindings incomplete')
    for name,refs in models.items():
        required={'csv','score_receipt'} if name=='a0' else {'csv','score_receipt','weights','train_receipt','sidecar'}
        if set(refs) != required: raise ValueError('model evidence incomplete')
        for ref in refs.values(): checked_ref(ref)
    expected_weights={x['arm'].lower():x['weights']['sha256'] for x in locks['models'] if x['arm'] in ('C','T','N') and int(x['seed'])==20261111}
    if any(models[k]['weights']['sha256'] != v for k,v in expected_weights.items()): raise ValueError('adapter weight mismatch')
    fingerprint=json.loads(checked_ref(sources['fingerprint']).read_text(encoding='utf8'))
    stable_sha=hashlib.sha256(json.dumps(fingerprint['stable'],sort_keys=True,separators=(',',':')).encode()).hexdigest()
    if stable_sha != fingerprint['stable_sha256'] or stable_sha != manifest['runtime_fingerprint_sha256'] or fingerprint['stable']['model_files']['model.safetensors-00001-of-00001.safetensors'] != BASE_WEIGHT_SHA:
        raise ValueError('base model fingerprint mismatch')
    if sources['previous_fingerprint']['sha256'] != locks['fingerprint']['sha256']:
        raise ValueError('baseline fingerprint binding mismatch')
    previous=json.loads(checked_ref(sources['previous_fingerprint']).read_text(encoding='utf8'))
    old=dict(previous['stable']); new=dict(fingerprint['stable'])
    old.pop('package_manifest_sha256'); new.pop('package_manifest_sha256')
    if old != new or hashlib.sha256(json.dumps(previous['stable'],sort_keys=True,separators=(',',':')).encode()).hexdigest() != previous['stable_sha256']:
        raise ValueError('runtime fingerprint differs from baseline')
    registration=json.loads(checked_ref(manifest['registration']).read_text(encoding='utf8'))
    receipt=json.loads(checked_ref(manifest['stage_receipt']).read_text(encoding='utf8'))
    if receipt.get('stage') != 'readout-extraction' or receipt.get('status') != 'ok' or receipt.get('exit_code') != 0:
        raise ValueError('extraction receipt not successful')
    ready_path=directory/'extraction-ready.json'
    if not any(Path(x['path']).resolve() == ready_path.resolve() and x['sha256'] == sha256(ready_path) for x in receipt.get('outputs',[])):
        raise ValueError('extraction receipt does not bind ready marker')
    ready=json.loads(ready_path.read_text(encoding='utf8'))
    if ready.get('status') != 'all-models-complete' or ready.get('run_id') != manifest.get('run_id') or ready.get('registration_sha256') != manifest['registration']['sha256'] or ready.get('files') != manifest.get('files') or ready.get('replay') != manifest.get('replay') or ready.get('shared_smoke') != manifest.get('shared_smoke'):
        raise ValueError('ready marker mismatch')
    if registration.get('run_id') != manifest.get('run_id') or registration.get('sources') != sources or registration.get('models') != models:
        raise ValueError('registration binding mismatch')
    replay=manifest['replay']
    if set(replay) != {'a0','c','t','n'}: raise ValueError('replay incomplete')
    for name,ref in replay.items():
        evidence=json.loads(checked_ref(ref).read_text(encoding='utf8'))
        if evidence.get('status') != 'pass' or evidence.get('model') != name: raise ValueError('replay not passed')
    smoke=json.loads(checked_ref(manifest['shared_smoke']).read_text(encoding='utf8'))
    if smoke.get('status') != 'pass' or set(smoke['model_batch_sha256']) != {'a0','c','t','n'} or any(len(v)!=2 for v in smoke['model_batch_sha256'].values()) or len({tuple(v) for v in smoke['model_batch_sha256'].values()}) != 1:
        raise ValueError('shared projector smoke not passed')
    files = manifest.get('files')
    if not isinstance(files,list): raise ValueError('manifest files must be list')
    byname = {f['path']: f for f in files}
    if len(byname) != len(files) or set(byname) != {'rows.jsonl', *ARRAYS, *SCORES}:
        raise ValueError('feature file list mismatch')
    for name, meta in byname.items():
        path = directory/name
        if not path.is_file() or path.stat().st_size != meta['bytes'] or sha256(path) != meta['sha256']:
            raise ValueError('file integrity mismatch: '+name)
    val, test = jsonl(val_path), jsonl(test_path)
    if len(val) != 1000 or len(test) != 2500:
        raise ValueError('source count mismatch')
    for items in (val, test):
        if len({r['id'] for r in items}) != len(items) or len({r['source_group_id'] for r in items}) != len(items):
            raise ValueError('source identities not unique')
    if {r['source_group_id'] for r in val} & {r['source_group_id'] for r in test}:
        raise ValueError('train and test groups overlap')
    if {g:sum(r['generator']==g for r in val) for g in ('real','stable_diffusion_v_1_4')} != {'real':500,'stable_diffusion_v_1_4':500}:
        raise ValueError('val source counts mismatch')
    if {g:sum(r['generator']==g for r in test) for g in ('real','stable_diffusion_v_1_4','ADM','BigGAN')} != {'real':1000,'stable_diffusion_v_1_4':500,'ADM':500,'BigGAN':500}:
        raise ValueError('test source counts mismatch')
    expected = expected_rows(val, test)
    rows = jsonl(directory/'rows.jsonl')
    if len(rows) != 27500 or rows != expected:
        raise ValueError('row identity or order mismatch')
    arrays = {}
    for name, vectors in ARRAYS.items():
        info = byname[name]
        if info.get('shape') != [27500,3,2048] or info.get('dtype') != '<u2' or info.get('logical_dtype') != 'bfloat16' or info.get('vector_names') != vectors:
            raise ValueError('array metadata mismatch: '+name)
        ar = np.load(directory/name, mmap_mode='r', allow_pickle=False)
        if ar.shape != (27500,3,2048) or ar.dtype.str != '<u2': raise ValueError('array shape/dtype mismatch')
        arrays[name] = ar
    return manifest, rows, arrays


def read_scores(path):
    result = np.empty(27500, dtype=float)
    with Path(path).open(encoding='utf8', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['index','logit_a','logit_b','score']: raise ValueError('score schema mismatch')
        for i in range(27500):
            row = next(reader,None)
            if row is None or row['index'] != str(i): raise ValueError('score order mismatch')
            a,b,s = (float(row[k]) for k in ('logit_a','logit_b','score'))
            if not np.isfinite([a,b,s]).all() or b-a != s: raise ValueError('invalid logits')
            result[i]=s
        if next(reader,None) is not None: raise ValueError('extra scores')
    return result
