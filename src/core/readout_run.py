"""Frozen answer readout candidate: register, CPU preflight, or authorized Linux run.

The run uses the old stage receipt/fingerprint mechanism and shared GPU flock.
The four models run sequentially in the parent; spawned workers only render pixels.
"""
import argparse
import csv
import gc
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import sys
import uuid
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby, islice
from pathlib import Path

from score_helpers import sha, write_json_new, bit_equal, finite_score
from readout_rows import expand_rows, write_rows
from heldout_manifest import PixelGate

HERE = Path(__file__).resolve().parent
PLAN_SHA = '0e99e786f54636248489ecc15b9e0822140c6c30f5facac5bb450d4f7ff1bb1b'
FREEZE_SHA = 'd2c4c4ec48d4e5a6a1a2802926650dab4e5cdfd250298bcc9abcdd986d973b17'
LOCK_SHA = '87638e459f957cf5ac16d65a5b9b445ed32e18d4b77f7835a291e18dbbf5fd12'
A0_CSV_SHA = 'c0e930ab3a732a6a8b01d8b824bd9d8ea04262d0042cb61bef44e79fc944165e'
MODEL_IDS = ('A0', 'C-20261111', 'T-20261111', 'N-20261111')
KEYS = ('a0', 'c', 't', 'n')
FLAGS = {'exploratory': True, 'confirmatory': False, 'registration_blocked': True, 'old_confirmatory_stop_lifted': False}
VECTOR_SHARED = ['all', 'top-row', 'other-rows']
VECTOR_LANGUAGE = ['layer-8', 'layer-16', 'final-norm']
SOURCE_FILES = ('readout_rows.py','readout_views.py','readout_capture.py','readout_run.py')
GPU_LOCK = './runs/gpu.lock'


def load_json(path):
    with Path(path).open(encoding='utf8') as f: return json.load(f)

def ref(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file(): raise ValueError('not a file: '+str(path))
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}

def check_ref(item):
    actual = ref(item['path'])
    if actual != item: raise ValueError('bound file changed: '+item['path'])
    return Path(item['path'])

def receipt_binds(receipt_path, file_path):
    from stage import validate_receipt
    receipt = validate_receipt(receipt_path)
    if receipt['stage'] != 'score': raise ValueError('not a score receipt')
    target = Path(file_path).resolve()
    if not any(Path(x['path']).resolve() == target and x['sha256'] == sha(target) for x in receipt['outputs']):
        raise ValueError('receipt does not bind score CSV')
    return receipt

def read_locked_source(path):
    path=Path(path)
    if sha(path)!=LOCK_SHA or path.with_suffix('.sha256').read_text(encoding='ascii').strip()!=LOCK_SHA:
        raise ValueError('old lock or its registration sidecar mismatch')
    lock=load_json(path)
    if lock.get('a0',{}).get('status') != 'locked': raise ValueError('old A0 lock missing')
    return lock


class TestOnlyGate(PixelGate):
    """Use the existing PixelGate.open checks after validating only the bound test manifest."""
    def __init__(self, lock, test_root):
        from lock_v06 import checked
        manifest=checked(lock['manifests']['test'])
        if sha(manifest) != lock['manifest_sha256']['test']: raise ValueError('test manifest mismatch')
        self.rows=[json.loads(line) for line in manifest.read_text(encoding='utf8').splitlines()]
        if len(self.rows)!=2500 or len({r['id'] for r in self.rows})!=2500: raise ValueError('test identity mismatch')
        self.root=Path(test_root).resolve()
        assets=load_json(checked(lock['assets_registration']))
        if self.root != Path(assets['image_root']).resolve(): raise ValueError('test image root mismatch')
        self.allowed={}; self.row_by_id={r['id']:r for r in self.rows}
        for row in self.rows:
            if row['split']!='test' or type(row['label']) is not int or row['label'] not in (0,1) or not all(isinstance(row[k],str) and row[k] for k in ('id','source_group_id','generator','source')): raise ValueError('invalid test metadata')
            relative=Path(row['image_path'])
            if relative.is_absolute() or '..' in relative.parts or relative.name != row['id']+'.png': raise ValueError('unsafe test image path')
            target=(self.root/relative.name).resolve()
            if not target.is_relative_to(self.root): raise ValueError('test image escapes root')
            self.allowed[row['id']]=target


def register(config, out):
    from fingerprint import stable_hash
    from lock_v06 import checked
    from stage import validate_receipt, verify_package
    verify_package()
    c = load_json(config)
    for k in ('plan','freeze','contract','lock','fingerprint','model','fonts','val_root','test_root','run_dir'):
        if not Path(c[k]).is_absolute(): raise ValueError('absolute path required: '+k)
    if Path(c['run_dir']).exists(): raise FileExistsError(c['run_dir'])
    if sha(c['plan']) != PLAN_SHA or sha(c['freeze']) != FREEZE_SHA or sha(c['lock']) != LOCK_SHA:
        raise ValueError('frozen source hash mismatch')
    freeze = load_json(c['freeze'])
    if freeze['gpu_run_granted_by_this_record'] or freeze['old_confirmatory_stop_lifted']:
        raise ValueError('unexpected freeze status')
    lock = read_locked_source(c['lock'])
    previous_path = checked(lock['fingerprint'])
    previous = load_json(previous_path)
    current = load_json(c['fingerprint'])
    for item in (previous, current):
        if item['stable_sha256'] != stable_hash(item['stable']): raise ValueError('invalid stable fingerprint')
    old = dict(previous['stable']); new = dict(current['stable'])
    old.pop('package_manifest_sha256'); new.pop('package_manifest_sha256')
    if old != new or current['stable']['package_manifest_sha256'] != sha(HERE/'package-manifest.json'):
        raise ValueError('fingerprint differs beyond package')
    if not all(Path(c[k]).is_dir() for k in ('model','fonts','val_root','test_root')):
        raise ValueError('missing runtime directory')
    if type(c.get('min_free_bytes')) is not int or c['min_free_bytes'] < 1_900_000_000:
        raise ValueError('specify min_free_bytes >= 1900000000 including local temporary needs')
    if set(c['replay']) != set(KEYS): raise ValueError('four replay sources required')
    sources = {'plan':ref(c['plan']), 'freeze':ref(c['freeze']), 'contract':ref(c['contract']), 'lock':ref(c['lock']),
               'fingerprint':ref(c['fingerprint']), 'previous_fingerprint':ref(previous_path),
               'package_manifest':ref(HERE/'package-manifest.json'), 'lock_sidecar':ref(Path(c['lock']).with_suffix('.sha256')),
               'assets_registration':ref(checked(lock['assets_registration'])),
               'val_manifest':ref(checked(lock['manifests']['val'])), 'test_manifest':ref(checked(lock['manifests']['test']))}
    if sha(HERE/'manifest-val.jsonl') != sources['val_manifest']['sha256']:
        raise ValueError('candidate validation manifest mismatch')
    for name in SOURCE_FILES: sources['code:'+name] = ref(HERE/name)
    items = {}
    for key, arm in zip(KEYS, ('A0','C','T','N')):
        replay = c['replay'][key]
        if not Path(replay['csv']).is_absolute() or not Path(replay['receipt']).is_absolute(): raise ValueError('absolute replay sources required')
        rec = receipt_binds(replay['receipt'], replay['csv'])
        if rec['fingerprint']['stable_sha256'] != previous['stable_sha256']: raise ValueError('replay fingerprint mismatch')
        if key == 'a0' and sha(replay['csv']) != A0_CSV_SHA: raise ValueError('wrong A0 clean replay')
        entries = {'csv':ref(replay['csv']), 'score_receipt':ref(replay['receipt'])}
        if key != 'a0':
            item = next(x for x in lock['models'] if x['arm'] == arm and x['seed'] == 20261111)
            weights, receipt = checked(item['weights']), checked(item['train_receipt'])
            train_rec = validate_receipt(receipt)
            if train_rec['stage'] != 'train' or not any(Path(x['path']).resolve() == weights.resolve() and x['sha256'] == sha(weights) for x in train_rec['outputs']):
                raise ValueError('training receipt does not bind weight')
            sidecars = [Path(x['path']) for x in rec['outputs'] if Path(x['path']).name == 'sidecar.json']
            if len(sidecars) != 1: raise ValueError('missing direct replay sidecar')
            side = load_json(sidecars[0])
            expected = {'status':'ok','arm':arm,'seed':20261111,'split':'test','pipeline':'direct','batch_size':16,'rows':32500,
                        'weights_sha256':sha(weights),'lock_sha256':LOCK_SHA,'manifest_sha256':lock['manifest_sha256']['test'],
                        'scores_sha256':sha(replay['csv']),'stable_fingerprint_sha256':previous['stable_sha256']}
            if any(side.get(k)!=v for k,v in expected.items()): raise ValueError('direct replay sidecar mismatch')
            entries.update(weights=ref(weights), train_receipt=ref(receipt), sidecar=ref(sidecars[0]))
        items[key] = entries
    obj = {'schema':'answer-readout-registration-v01', **FLAGS, 'run_id':'answer-readout-'+uuid.uuid4().hex,
           'sources':sources, 'models':items, 'model_ids':list(MODEL_IDS),
           'runtime':{k:str(Path(c[k]).resolve()) for k in ('model','fonts','val_root','test_root','run_dir')},
           'min_free_bytes':c['min_free_bytes'], 'fingerprint_stable_sha256':current['stable_sha256'],
           'batch':16, 'workers':8, 'seed':20261111, 'gpu_authorized':False}
    write_json_new(out,obj)
    return obj

def validate_registration(path, expected_sha):
    if not expected_sha or sha(path) != expected_sha: raise ValueError('registration hash mismatch')
    r = load_json(path)
    if r.get('schema') != 'answer-readout-registration-v01' or any(r.get(k) != v for k,v in FLAGS.items()) or r.get('gpu_authorized') is not False or r.get('model_ids') != list(MODEL_IDS) or r.get('workers') != 8 or r.get('batch') != 16:
        raise ValueError('invalid registration')
    if set(r['models']) != set(KEYS): raise ValueError('missing model binding')
    required = {'plan','freeze','contract','lock','fingerprint','previous_fingerprint','package_manifest','lock_sidecar','assets_registration','val_manifest','test_manifest'} | {'code:'+name for name in SOURCE_FILES}
    if set(r['sources']) != required: raise ValueError('incomplete source binding')
    if any(set(r['models'][key]) != ({'csv','score_receipt'} if key == 'a0' else {'csv','score_receipt','weights','train_receipt','sidecar'}) for key in KEYS):
        raise ValueError('incomplete model binding')
    for value in r['sources'].values(): check_ref(value)
    for value in r['models'].values():
        for item in value.values(): check_ref(item)
    if r['sources']['plan']['sha256'] != PLAN_SHA or r['sources']['freeze']['sha256'] != FREEZE_SHA or r['sources']['lock']['sha256'] != LOCK_SHA:
        raise ValueError('freeze binding mismatch')
    for name in SOURCE_FILES:
        if Path(r['sources']['code:'+name]['path']) != HERE/name: raise ValueError('candidate code path mismatch')
    return r

def preflight(path, expected_sha):
    from stage import verify_package, validate_receipt
    from preflight import verify_model
    from render_views import configure_fonts
    r = validate_registration(path, expected_sha)
    verify_package(); verify_model(r['runtime']['model']); configure_fonts(r['runtime']['fonts'])
    for value in r['models'].values():
        receipt_binds(value['score_receipt']['path'],value['csv']['path'])
        if 'train_receipt' in value: validate_receipt(value['train_receipt']['path'])
    dest = Path(r['runtime']['run_dir'])
    if dest.exists(): raise FileExistsError(dest)
    if not dest.parent.is_dir(): raise FileNotFoundError('run parent directory missing')
    free = shutil.disk_usage(dest.parent).free
    if free < r['min_free_bytes']: raise OSError('insufficient free disk: '+str(free))
    return {'run_id':r['run_id'], 'available_bytes':free, 'required_bytes':r['min_free_bytes']}

_worker_gate = None

def worker_init(gate, fonts):
    global _worker_gate
    _worker_gate = gate
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    import torch
    torch.set_num_threads(1)
    from render_entry import activate
    from render_views import configure_fonts
    activate(); configure_fonts(fonts)

def prepare_group(job):
    source, requests = job
    from PIL import Image
    from readout_views import eval_readout_view
    from render_views import eval_view
    if source['split'] == 'test':
        image,_ = _worker_gate.open(source)
    else:
        if sha(source['image_path']) != source['processed_sha256']: raise ValueError('validation image changed')
        with Image.open(source['image_path']) as im:
            if im.size != (448,448) or im.mode != 'RGB': raise ValueError('unexpected val image')
            image = im.copy()
    result = []
    for index, view, old in requests:
        rendered,_ = (eval_view if old else eval_readout_view)(image.copy(), source, view)
        result.append((index,rendered))
    return result

def ordered_prepare(pool, entries):
    """Submit bounded contiguous-image jobs; results arrive in original order."""
    def jobs():
        for _, group in groupby(entries, key=lambda e:(e[1]['split'],e[1]['id'])):
            group = list(group)
            yield group[0][1], [(index,view,old) for index,_,view,old in group]
    source = iter(jobs()); pending = deque()
    for _ in range(16):
        try: pending.append(pool.submit(prepare_group,next(source)))
        except StopIteration: break
    while pending:
        yield from pending.popleft().result()
        try: pending.append(pool.submit(prepare_group,next(source)))
        except StopIteration: pass

def batches(items, batch=16):
    it=iter(items)
    while True:
        chunk=list(islice(it,batch))
        if not chunk: return
        yield chunk

def replay_spans(total):
    if total < 16: raise ValueError('replay requires full first batch')
    tail = total % 16 or 16
    first = list(range(16)); last = list(range(total-tail,total))
    return [first] if first == last else [first,last]

def replay_entries(csv_path, key, test_rows):
    from render_views import TEST
    views = ('clean',) if key == 'a0' else TEST
    with Path(csv_path).open(encoding='utf8',newline='') as f: records=list(csv.DictReader(f))
    if len(records) != len(test_rows)*len(views): raise ValueError('replay CSV row count mismatch')
    seed = '0' if key == 'a0' else '20261111'
    for i,row in enumerate(records):
        src=test_rows[i//len(views)]; view=views[i%len(views)]; length=min(16,len(records)-(i//16)*16)
        expected={'image_id':src['id'],'source_group_id':src['source_group_id'],'generator':src['generator'],'label':str(src['label']),'view':view,'split':'test','status':'ok', 'arm':key.upper(), 'pipeline':'A0' if key=='a0' else 'direct', 'seed':seed,
                  'batch_index':str(i//16),'batch_len':str(length),'position':str(i%16)}
        if any(row.get(k)!=v for k,v in expected.items()) or not finite_score(row['logit_a'],row['logit_b'],row['score']):
            raise ValueError('original CSV identity, order or score mismatch at '+str(i))
    spans = replay_spans(len(records))
    selected = [[(i,test_rows[i//len(views)],views[i%len(views)],True) for i in span] for span in spans]
    return records,selected

def replay_check(records, selected, ordered, forward):
    evidence=[]
    for span in selected:
        prepared=list(ordered(span))
        if [i for i,_ in prepared] != [x[0] for x in span]: raise ValueError('replay order changed')
        scores,_,_=forward([im for _,im in prepared])
        if len(scores) != len(span): raise ValueError('replay batch length changed')
        for (i,_,_,_), (a,b,s) in zip(span,scores):
            if not bit_equal(a, records[i]['logit_a']) or not bit_equal(b,records[i]['logit_b']): raise ValueError('original replay logits mismatch at '+str(i))
            evidence.append({'index':i,'image_id':records[i]['image_id'],'view':records[i]['view'],'batch_index':int(records[i]['batch_index']),'batch_len':int(records[i]['batch_len']),'position':int(records[i]['position']),'logit_a':a,'logit_b':b})
    return evidence

def feature_entries(rowmap, source_map, indices=None):
    indices = range(len(rowmap)) if indices is None else indices
    for i in indices:
        row=rowmap[i]; source=source_map[(row['split'],row['image_id'])]
        if row['label'] != source['label'] or row['source_group_id'] != source['source_group_id'] or row['generator'] != source['generator']:
            raise ValueError('row map identity mismatch')
        yield i,source,row['view'],False

def smoke_values(rowmap, source_map, ordered, forward):
    import torch
    result=[]
    for span in replay_spans(len(rowmap)):
        prepared=list(ordered(feature_entries(rowmap,source_map,span)))
        if [x[0] for x in prepared] != span: raise ValueError('feature smoke order')
        _,_,projector=forward([x[1] for x in prepared])
        result.append(projector.detach().cpu().contiguous().view(torch.uint16).clone())
    return result

def compare_smoke(reference, observed):
    import torch
    if len(reference)!=len(observed) or any(not torch.equal(a,b) for a,b in zip(reference,observed)):
        raise ValueError('cross-model projector smoke mismatch')


def write_model(key, rowmap, source_map, ordered, forward, out, hidden=2048):
    from readout_capture import BF16Writer
    out=Path(out); shape=(len(rowmap),3,hidden)
    language=BF16Writer(out/(key+'-language.npy'),shape)
    shared=BF16Writer(out/'shared-projector.npy',shape) if key == 'a0' else None
    total=0
    with (out/(key+'-scores.csv')).open('x',encoding='utf8',newline='') as f:
        writer=csv.writer(f); writer.writerow(['index','logit_a','logit_b','score'])
        for chunk in batches(ordered(feature_entries(rowmap,source_map)),16):
            ids=[x[0] for x in chunk]
            if ids != list(range(total,total+len(chunk))): raise ValueError('feature output order changed')
            values,lang,projector=forward([x[1] for x in chunk])
            if len(values) != len(chunk) or lang.shape != (len(chunk),3,hidden) or projector.shape != (len(chunk),3,hidden): raise ValueError('invalid capture shape')
            if not all(finite_score(*score) for score in values): raise ValueError('invalid score')
            language.append(lang)
            if shared: shared.append(projector)
            for index,(a,b,s) in zip(ids,values): writer.writerow((index,repr(a),repr(b),repr(s)))
            total += len(chunk)
    if total != len(rowmap): raise ValueError('incomplete scoring')
    language.finish()
    if shared: shared.finish()

def output_files(out, count, hidden):
    import numpy as np
    out=Path(out); result=[]
    names=['rows.jsonl','shared-projector.npy'] + [x+'-language.npy' for x in KEYS] + [x+'-scores.csv' for x in KEYS]
    if list(out.glob('*.partial')): raise ValueError('partial arrays remain')
    for name in names:
        path=out/name
        if not path.is_file(): raise ValueError('missing output '+name)
        item={'path':name,'bytes':path.stat().st_size,'sha256':sha(path)}
        if name.endswith('.npy'):
            arr=np.load(path,mmap_mode='r',allow_pickle=False)
            if arr.dtype != np.dtype('<u2') or arr.shape != (count,3,hidden): raise ValueError('array shape/dtype mismatch')
            item.update(dtype='<u2',logical_dtype='bfloat16',shape=list(arr.shape),vector_names=VECTOR_SHARED if name.startswith('shared') else VECTOR_LANGUAGE)
            del arr
        if name == 'rows.jsonl':
            with path.open(encoding='utf8') as f:
                seen=0
                for seen,line in enumerate(f,1):
                    if json.loads(line).get('index') != seen-1: raise ValueError('invalid row index')
            if seen != count: raise ValueError('invalid row count')
        elif name.endswith('-scores.csv'):
            with path.open(encoding='utf8',newline='') as f:
                reader=csv.DictReader(f)
                if reader.fieldnames != ['index','logit_a','logit_b','score']: raise ValueError('invalid score columns')
                seen=0
                for seen,row in enumerate(reader,1):
                    if row['index'] != str(seen-1) or not finite_score(row['logit_a'],row['logit_b'],row['score']): raise ValueError('invalid score row')
            if seen != count: raise ValueError('invalid score count')
        result.append(item)
    return result

def final_manifest(reg, registration, receipt, out, count=27500, hidden=2048):
    from stage import validate_receipt
    if validate_registration(registration,sha(registration)) != reg: raise ValueError('registration mismatch')
    out=Path(out); rec=validate_receipt(receipt)
    if rec['stage'] != 'readout-extraction': raise ValueError('wrong stage receipt')
    ready=out/'extraction-ready.json'
    if not any(Path(x['path']).resolve()==ready.resolve() and x['sha256']==sha(ready) for x in rec['outputs']): raise ValueError('receipt does not bind ready marker')
    state=load_json(ready)
    if state.get('run_id')!=reg['run_id'] or state.get('status')!='all-models-complete' or state.get('registration_sha256')!=sha(registration): raise ValueError('ready marker mismatch')
    if set(state['replay']) != set(KEYS): raise ValueError('missing replay evidence')
    for key,evidence in state['replay'].items():
        replay_path=check_ref(evidence); replay=load_json(replay_path)
        if replay.get('status') != 'pass' or replay.get('model') != key or replay.get('source_csv_sha256') != reg['models'][key]['csv']['sha256']: raise ValueError('replay evidence mismatch')
    smoke=load_json(check_ref(state['shared_smoke']))
    if smoke.get('status') != 'pass' or set(smoke.get('model_batch_sha256',{})) != set(KEYS) or smoke.get('indices') != replay_spans(count): raise ValueError('shared smoke evidence mismatch')
    files=output_files(out,count,hidden)
    if files != state['files']: raise ValueError('outputs changed after extraction')
    result={'schema':'answer-readout-features-v01',**FLAGS,'complete':True,'run_id':reg['run_id'],
            'model_ids':list(MODEL_IDS),'count':count,'files':files,'sources':reg['sources'],'models':reg['models'],
            'registration':ref(registration),'stage_receipt':ref(receipt),'runtime_fingerprint_sha256':reg['fingerprint_stable_sha256'],
            'batch_size':16,'workers':8,'seed':20261111,'replay':state['replay'],'shared_smoke':state['shared_smoke']}
    write_json_new(out/'feature-manifest.json',result)
    return result


def load_runtime(reg, key):
    import torch
    from score_a0 import load_original
    from score_helpers import check_weight
    from stage import validate_receipt
    model, processor, prompt = load_original(reg['runtime']['model'])
    if key != 'a0':
        from model import attach_lora
        source=reg['models'][key]
        weight=source['weights']['path']
        saved=torch.load(weight,map_location='cpu',weights_only=True)
        receipt=validate_receipt(source['train_receipt']['path'])
        check_weight(saved,20261111,sha(weight),receipt,weight,key.upper())
        attach_lora(model)
        own=dict(model.named_parameters())
        if set(saved['state']) != {n for n,p in own.items() if p.requires_grad}: raise ValueError('adapter state mismatch')
        for name,value in saved['state'].items(): own[name].data.copy_(value.to(own[name].device))
    model.eval()
    return model,processor,prompt

def runtime_forward(runtime, images):
    import torch
    from readout_capture import capture_forward
    model,processor,prompt=runtime
    inputs=processor(text=[prompt]*len(images),images=images,return_tensors='pt').to('cuda')
    torch.cuda.synchronize()
    return capture_forward(model,inputs)

def execute(path, expected_sha):
    if os.environ.get('GPU_WORKFLOW_LOCKED') != '1': raise PermissionError('shared GPU flock required')
    import torch
    from manifests import load_manifest
    from render_views import configure_fonts
    from render_entry import activate
    r=validate_registration(path,expected_sha)
    out=Path(r['runtime']['run_dir'])
    if not out.is_dir() or any(out.glob('*.partial')) or (out/'extraction-ready.json').exists(): raise ValueError('invalid new run directory')
    os.environ['TYPO_DATA_ROOT']=r['runtime']['val_root']
    val=load_manifest('val')
    gate=TestOnlyGate(read_locked_source(r['sources']['lock']['path']),r['runtime']['test_root'])
    test=gate.rows
    rowmap=expand_rows(val,test)
    source_map={(row['split'],row['id']):row for row in val+test}
    if len(source_map)!=len(val)+len(test): raise ValueError('source ID collision')
    configure_fonts(r['runtime']['fonts']); activate()
    write_rows(out/'rows.jsonl',rowmap)
    replay_evidence={}; smoke_evidence={}; reference=None
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=worker_init,initargs=(gate,r['runtime']['fonts'])) as pool:
        def ordered(entries): return ordered_prepare(pool,entries)
        for key in KEYS:
            runtime=load_runtime(r,key)
            def forward(images): return runtime_forward(runtime,images)
            records,selected=replay_entries(r['models'][key]['csv']['path'],key,test)
            evidence=replay_check(records,selected,ordered,forward)
            replay_path=out/(key+'-replay.json')
            write_json_new(replay_path,{**FLAGS,'status':'pass','model':key,'source_csv_sha256':r['models'][key]['csv']['sha256'],'rows':evidence})
            replay_evidence[key]=ref(replay_path)
            smoke=smoke_values(rowmap,source_map,ordered,forward)
            if reference is None: reference=smoke
            else: compare_smoke(reference,smoke)
            smoke_evidence[key]=[hashlib.sha256(v.numpy().tobytes()).hexdigest() for v in smoke]
            del runtime,smoke
            gc.collect(); torch.cuda.empty_cache()
        smoke_path=out/'shared-smoke.json'
        write_json_new(smoke_path,{**FLAGS,'status':'pass','comparison':'raw BF16 pooled projector values, first and last rowmap batches only',
                                   'indices':replay_spans(len(rowmap)),'model_batch_sha256':smoke_evidence})
        for key in KEYS:
            runtime=load_runtime(r,key)
            def forward(images): return runtime_forward(runtime,images)
            write_model(key,rowmap,source_map,ordered,forward,out)
            del runtime
            gc.collect(); torch.cuda.empty_cache()
    # Validate every input again before issuing readiness.
    validate_registration(path,expected_sha)
    ready={**FLAGS,'status':'all-models-complete','run_id':r['run_id'],'registration_sha256':expected_sha,
           'files':output_files(out,27500,2048),'replay':replay_evidence,'shared_smoke':ref(smoke_path)}
    write_json_new(out/'extraction-ready.json',ready)

def run(path, expected_sha):
    import fcntl
    from stage import run as stage_run
    info=preflight(path,expected_sha)
    r=validate_registration(path,expected_sha)
    out=Path(r['runtime']['run_dir'])
    with open(GPU_LOCK,'a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            # Repeat capacity check under lock and refuse any prior run directory.
            if shutil.disk_usage(out.parent).free < r['min_free_bytes']: raise OSError('insufficient free space')
            out.mkdir(exist_ok=False)
            stage_dir=out/'stages'; stage_dir.mkdir()
            receipt=stage_dir/'extraction.receipt.json'
            prereqs=[]
            for item in r['models'].values():
                prereqs.append(item['score_receipt'])
                if 'train_receipt' in item: prereqs.append(item['train_receipt'])
            spec={'stage':'readout-extraction','receipt':str(receipt),'outputs':[str(out/'extraction-ready.json')],
                  'prerequisites':[{'path':x['path'],'sha256':x['sha256']} for x in prereqs],
                  'asset_roots':[r['runtime']['model'],r['runtime']['fonts']],
                  'command':[sys.executable,str(HERE/'readout_run.py'),'_execute','--registration',str(Path(path).resolve()),'--registration-sha256',expected_sha],
                  'fingerprint':{'model':r['runtime']['model'],'fonts':r['runtime']['fonts'],'baseline':r['sources']['fingerprint']['path'],
                                 'observed_output':str(stage_dir/'fingerprint.json'),'stable_sha256':r['fingerprint_stable_sha256']}}
            spec_path=stage_dir/'extraction.spec.json'; write_json_new(spec_path,spec)
            os.environ['GPU_WORKFLOW_LOCKED']='1'
            try: rc=stage_run(spec_path)
            finally: os.environ.pop('GPU_WORKFLOW_LOCKED',None)
            receipt_data=load_json(receipt); receipt_data.update(FLAGS)
            receipt.write_text(json.dumps(receipt_data,indent=2,allow_nan=False),encoding='utf8')
            if rc: raise RuntimeError('extraction stage failed; no completion manifest')
            validate_registration(path,expected_sha)
            manifest=final_manifest(r,path,receipt,out)
            return manifest
        finally:
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    reg=sub.add_parser('register'); reg.add_argument('--config',required=True); reg.add_argument('--out',required=True)
    for name in ('preflight','run','_execute'):
        cmd=sub.add_parser(name); cmd.add_argument('--registration',required=True); cmd.add_argument('--registration-sha256',required=True)
    args=parser.parse_args()
    if args.action=='register':
        result=register(args.config,args.out); print(json.dumps({'run_id':result['run_id'],'registration_sha256':sha(args.out)}))
    elif args.action=='preflight': print(json.dumps(preflight(args.registration,args.registration_sha256)))
    elif args.action=='run': print(json.dumps({'run_id':run(args.registration,args.registration_sha256)['run_id'],'complete':True}))
    else: execute(args.registration,args.registration_sha256)
if __name__ == '__main__': main()
