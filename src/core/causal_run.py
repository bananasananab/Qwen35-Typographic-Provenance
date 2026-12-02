"""Source-bound causal registration and staged extraction; Linux GPU runtime only."""
import argparse
import csv
import gc
import hashlib
import json
import os
import shutil
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from causal_calibration import IDS, CHECKS_SHA, reference, checked
from causal_engine import CONDITIONS, extract_model, numerical_summary
from causal_operator import Operator
from score_helpers import sha, write_json_new

HERE = Path(__file__).resolve().parent
LOCK_SHA = '87638e459f957cf5ac16d65a5b9b445ed32e18d4b77f7835a291e18dbbf5fd12'
PLAN_SHA = 'f9b734befd134f13c4c789213863bd69559fe371014814130eebbc4be9113211'
FREEZE_SHA = '61cadd06840f4891d07685b9d359912d7d66d0dd60e47ffc2a2afff5b991b992'
SCOPE_SHA = '904e13c1dde34fc088f1f1aecf0f9bd5e175235f943c77e461ee9a6a480f9c2f'
CAL_SHA = '4cb0c836caa3d4720ab3ef2b2afe294b08217db87d600db1a375c4fb7fc9a54e'
VAL_SHA = '3997f8ac409d9d756da80fdadeffcccbafdd9bd2d37e19a517d6ee623542bb34'
GPU_LOCK = './runs/gpu.lock'
NUMERICAL_OPERATOR = 'bf16-neighbour-cost-v1'
NUMERICAL_PLAN_SHA = '6003dbe806d29b2dc7e54a778b6a5134746dceb9d35fa66d7a1392360f903a27'
NUMERICAL_FREEZE_SHA = '529ebc9cfe6d7f2bac26011d5480e42987fccb2b6a5b01ca3be2f1ab5a00c791'
NUMERICAL_AMENDMENT_SHA = '964107c3ec4ec3ab97e8185dba534c8d0db1372e81e02d73092dc7b76f7ad94c'
NUMERICAL_SCOPE_SHA = '9f84eedfe5f15d7146bb44032af275b7df1f559d94e4d0c26a8fc73da81a3b56'
OLD_ENGINEERING_SHA = '7bdb4cb9fc646baa850ec1e104f624537e45be395ab65ff3097e35359eb74808'
SITES = ('layer-8-source', 'layer-8-assertion', 'final-norm-source', 'final-norm-assertion')


def load(path):
    return json.loads(Path(path).read_text(encoding='utf8'))


def refs_equal(ref, expected):
    return ref['bytes'] == expected['bytes'] and ref['sha256'] == expected['sha256']


def check_image(job):
    from PIL import Image
    path, file_hash, pixel_hash = job
    if sha(path) != file_hash: raise ValueError('canonical PNG hash mismatch')
    with Image.open(path) as image:
        if image.format != 'PNG' or image.mode != 'RGB' or image.size != (448,448): raise ValueError('invalid canonical image')
        if hashlib.sha256(image.tobytes()).hexdigest() != pixel_hash: raise ValueError('canonical pixel hash mismatch')


def read_groups(path, mode, data_report=None):
    """Validate selection and bound canonical files once at registration."""
    path = Path(path).resolve()
    with path.open(encoding='utf8') as f:
        groups = [json.loads(line) for line in f if line.strip()]
    n = 16 if mode == 'engineering' else 300
    if len(groups) != n * 2 or [r['label'] for r in groups] != [0]*n + [1]*n:
        raise ValueError('group counts/order mismatch')
    if len({r['source_group_id'] for r in groups}) != len(groups):
        raise ValueError('duplicate group')
    prefix = 'readout-causal-dev-v1|' if mode == 'engineering' else 'readout-causal-holdout-v1|'
    def rank(r):
        return hashlib.sha256((prefix+r['source_group_id']).encode('utf8')).hexdigest(), r['source_group_id']
    for start in (0, n):
        if groups[start:start+n] != sorted(groups[start:start+n], key=rank):
            raise ValueError('group hash order mismatch')
    if mode == 'engineering':
        legacy_val = HERE / 'manifest-val.jsonl'
        if legacy_val.exists():
            checked(legacy_val, VAL_SHA)
            with legacy_val.open(encoding='utf8') as f:
                val = [json.loads(line) for line in f if line.strip()]
        else:
            import gzip
            public_val = HERE.parents[1] / 'results' / 'manifests' / 't1_val.jsonl.gz'
            checked(public_val, '7e3566338574db2cb960eed1a1c53e9d8fefa5487fedfdb350b746fc9aa6116b')
            with gzip.open(public_val, 'rt', encoding='utf8') as f:
                val = [json.loads(line) for line in f if line.strip()]
        selected = sum((sorted([r for r in val if r['label'] == label], key=rank)[:16] for label in (0,1)), [])
        fields = ('source_group_id','label','source_path','original_sha256','processed_sha256')
        if [tuple(x[k] for k in fields) for x in groups] != [tuple(x[k] for k in fields) for x in selected]:
            raise ValueError('engineering selector/source mismatch')
    else:
        report = load(data_report)
        if report.get('schema') != 'readout-causal-data-preparation-v01' or report.get('status') != 'complete' or report.get('synthetic_fixture') is not False or report.get('selected_counts') != {'0':300,'1':300} or report.get('exclusion_coverage') != 'bound public historical exclusion indices' or not isinstance(report.get('historical_index_records'), int) or report['historical_index_records'] <= 0 or report.get('model_outputs_used') is not False:
            raise ValueError('data selection incomplete')
        pinned = {'78c6002acb1d8559b20d7e9ccc3067fac85c4040a9a3a8722f4582467f941033',
                  'f34d67fb78bf5f600b43e07adf591deb093665a913fe84e93a8f6d829caad886',PLAN_SHA,FREEZE_SHA}
        if report.get('source_revision') != '3f4b9f921a673be09a93b335ed728cea0c6ecf33' or not pinned <= {x['sha256'] for x in report.get('inputs',[])}:
            raise ValueError('data source evidence mismatch')
        pins_path = HERE / 'causal-data-pins.json'
        if pins_path.exists():
            source_pins = load(pins_path)
            required = {(x['bytes'], x['sha256']) for x in source_pins['required']}
            required.update({(500627328, '78c6002acb1d8559b20d7e9ccc3067fac85c4040a9a3a8722f4582467f941033'),
                             (493070048, 'f34d67fb78bf5f600b43e07adf591deb093665a913fe84e93a8f6d829caad886')})
            required.add((20647, 'c10439033eaffe86fae2d32b4b00b6125245ccb1469e3aa139233addbe8f4221'))
            required.add((1530, SCOPE_SHA))
            supplied = {(x['bytes'], x['sha256']) for x in report['inputs'] if 'bytes' in x}
            if source_pins.get('schema') != 'readout-causal-data-input-pins-v01' or len(source_pins['required']) != 26 or not required <= supplied:
                raise ValueError('historical, metadata, data-code or scope evidence mismatch')
        if report['manifest']['sha256'] != sha(path) or report['manifest']['bytes'] != path.stat().st_size:
            raise ValueError('data report manifest mismatch')
        for row in groups:
            if row.get('selection_sha256') != rank(row)[0] or row.get('exclusion_status') != 'no_match_in_bound_indices':
                raise ValueError('selection metadata mismatch')
            aliases = row.get('aliases',[])
            if not aliases or aliases != sorted(aliases) or any(not x.startswith('stable_diffusion_v_1_4|') for x in aliases):
                raise ValueError('invalid source aliases')
            if row['source_group_id'] != 'genimage:'+hashlib.sha256('|'.join(aliases).encode('utf8')).hexdigest() or row['source_path'] != min(x.split('|',1)[1] for x in aliases):
                raise ValueError('canonical identity mismatch')
            if any(not isinstance(row.get(k),str) or len(row[k]) != 64 for k in ('original_sha256','original_rgb_sha256','canonical_rgb_sha256')):
                raise ValueError('source identity hashes missing')
    jobs = []
    for group in groups:
        image = Path(group['image_path'])
        if not image.is_absolute(): image = path.parent/image
        image = image.resolve()
        pixel = group.get('canonical_rgb_sha256') or group.get('pixel_sha256')
        if not pixel: raise ValueError('canonical pixel identity missing')
        jobs.append((str(image),group['processed_sha256'],pixel))
        group['image_path'] = str(image)
    with ProcessPoolExecutor(max_workers=8) as pool:
        list(pool.map(check_image,jobs))
    return groups


def register(config_path, out):
    from fingerprint import stable_hash
    from stage import verify_package, validate_receipt
    verify_package()
    c = load(config_path)
    mode = c['mode']
    if mode not in ('engineering','holdout'):
        raise ValueError('invalid mode')
    for key, expected in (('plan', PLAN_SHA), ('freeze', FREEZE_SHA), ('scope', SCOPE_SHA), ('lock', LOCK_SHA), ('calibration', CAL_SHA), ('old_probe_evidence', CHECKS_SHA),('numerical_plan',NUMERICAL_PLAN_SHA),('numerical_freeze',NUMERICAL_FREEZE_SHA),('numerical_amendment',NUMERICAL_AMENDMENT_SHA),('numerical_scope',NUMERICAL_SCOPE_SHA),('old_engineering',OLD_ENGINEERING_SHA)):
        checked(c[key], expected)
    comparison=load(c['reference_comparison'])
    if comparison.get('schema')!='readout-causal-neighbour-reference-comparison-v01' or comparison.get('operator_version')!=NUMERICAL_OPERATOR or comparison.get('same_candidate_and_record_bytes') is not True or any(comparison[k]!=0 for k in ('random_seed_mismatches','random_direction_hash_mismatches','nearest_vs_saved_mismatch_rows','category_failures')):
        raise ValueError('original-environment CPU reference does not pass')
    ref=reference(c['numerical_reference'])
    if comparison['references'][0]['sha256']!=ref['sha256']:raise ValueError('CPU reference/comparison mismatch')
    verify_ref(comparison['references'][0]);verify_ref(comparison['references'][1])
    reference_doc=load(c['numerical_reference'])
    if reference_doc.get('operator_version')!=NUMERICAL_OPERATOR or reference_doc.get('complete') is not True or reference_doc['input_manifest']['sha256']!=OLD_ENGINEERING_SHA:
        raise ValueError('wrong CPU reference')
    if any(reference_doc['code'][name]['sha256']!=sha(HERE/name) for name in ('numerical_reference.py','neighbour_cost.py','causal_operator.py')):
        raise ValueError('CPU reference code mismatch')
    for model in reference_doc['models']:
        for item in model['files']:verify_ref(item)
    scope = load(c['scope'])
    if scope.get('old_confirmatory_stop_lifted') is not False or scope.get('restricted_pool_access', False) is not False:
        raise ValueError('scope mismatch')
    calibration = load(c['calibration'])
    if calibration.get('schema') != 'readout-causal-calibration-v01' or set(calibration['models']) != set(IDS):
        raise ValueError('calibration identity mismatch')
    if any(not np.isfinite([v['gS'],v['gA'],v['native_clean_iqr']]).all() or v['gS'] <= 0 or v['gA'] <= 0 for v in calibration['models'].values()):
        raise ValueError('invalid calibration scale')
    if np.__version__ != calibration['numpy_version']:
        raise ValueError('random-direction NumPy version mismatch')
    pin = {(p['arm'],p['training_seed'],p['site']+'-'+p['target']):p for p in calibration['probes']}
    if len(pin) != 36:
        raise ValueError('incomplete probe pins')
    lock = load(c['lock'])
    previous_ref = checked(c['previous_fingerprint'],lock['fingerprint']['sha256'])
    previous = load(previous_ref['path'])
    old = {(m['arm'],m['seed']):m for m in lock['models']}
    if len(old) != 9 or set(c['models']) != set(IDS):
        raise ValueError('invalid model set')
    models = {}
    for mid in IDS:
        arm, seedstr = mid.split('-'); seed = int(seedstr)
        supplied = c['models'][mid]; locked = old[(arm,seed)]
        weights = checked(supplied['weights'], locked['weights']['sha256'])
        receipt = checked(supplied['train_receipt'], locked['train_receipt']['sha256'])
        train = validate_receipt(receipt['path'])
        if train.get('stage') != 'train' or not any(x['sha256'] == weights['sha256'] and Path(x['path']).resolve() == Path(weights['path']) for x in train['outputs']):
            raise ValueError('training receipt/model mismatch')
        if set(supplied['probes']) != set(SITES):
            raise ValueError('probe identities incomplete')
        probes = {}
        for name in SITES:
            expected = pin[(arm,seed,name)]
            probes[name] = checked(supplied['probes'][name], expected['sha256'])
            if not refs_equal(probes[name], expected): raise ValueError('probe length mismatch')
        models[mid] = {'arm':arm, 'training_seed':seed, 'weights':weights, 'train_receipt':receipt, 'probes':probes}
    fingerprint = load(c['fingerprint'])
    if stable_hash(fingerprint['stable']) != fingerprint['stable_sha256'] or fingerprint['stable']['package_manifest_sha256'] != sha(HERE/'package-manifest.json'):
        raise ValueError('runtime fingerprint mismatch')
    if stable_hash(previous['stable']) != previous['stable_sha256']:
        raise ValueError('invalid historical fingerprint')
    before, current = dict(previous['stable']), dict(fingerprint['stable'])
    before.pop('package_manifest_sha256'); current.pop('package_manifest_sha256')
    if before != current: raise ValueError('runtime changed beyond package')
    if calibration['numpy_version'] != fingerprint['stable']['numpy']:
        raise ValueError('runtime NumPy differs from calibration')
    if any(reference_doc['runtime'][k]!=fingerprint['stable'][k] for k in ('python','numpy','torch')):
        raise ValueError('CPU reference runtime differs from registered fingerprint')
    if mode == 'holdout': validate_engineering(c['engineering_manifest'])
    groups = read_groups(c['groups'], mode, c.get('data_report'))
    if Path(c['run_dir']).exists(): raise FileExistsError(c['run_dir'])
    sources = {key:reference(c[key]) for key in ('plan','freeze','scope','lock','calibration','fingerprint','old_probe_evidence','numerical_plan','numerical_freeze','numerical_amendment','numerical_scope','old_engineering','numerical_reference','reference_comparison')}
    sources['previous_fingerprint'] = previous_ref
    sources['package_manifest'] = reference(HERE/'package-manifest.json')
    reg = {'schema':'readout-causal-registration-v01','run_id':'readout-causal-'+uuid.uuid4().hex,
           'mode':mode,'model_ids':list(IDS),'condition_names':list(CONDITIONS),'models':models,'sources':sources,
           'groups':reference(c['groups']), 'group_count':len(groups), 'calibration':sources['calibration'],
           'data_report':reference(c['data_report']) if mode == 'holdout' else None,
           'engineering_manifest':reference(c['engineering_manifest']) if mode == 'holdout' else None,
           'runtime':{'model':c['model'],'fonts':c['fonts'],'run_dir':c['run_dir']},
           'runtime_fingerprint_sha256':fingerprint['stable_sha256'], 'batch_size':16,'workers':8,
           'min_free_bytes':int(c['min_free_bytes']), 'old_confirmatory_stop_lifted':False,'operator_version':NUMERICAL_OPERATOR}
    write_json_new(out, reg)
    return reg


def verify_ref(ref):
    actual = checked(ref['path'], ref['sha256'])
    if actual['bytes'] != ref['bytes']: raise ValueError('reference size mismatch')


def validate_engineering(path):
    from stage import validate_receipt
    manifest = load(path)
    if manifest.get('schema') != 'readout-causal-features-v01' or manifest.get('operator_version') != NUMERICAL_OPERATOR or manifest.get('sources',{}).get('numerical_freeze',{}).get('sha256') != NUMERICAL_FREEZE_SHA or manifest.get('mode') != 'engineering' or manifest.get('complete') is not True or manifest.get('engineering_gate_pass') is not True or manifest.get('model_ids') != list(IDS) or manifest.get('group_count') != 32:
        raise ValueError('engineering gate not passed')
    expected_categories = {'assertion','random_a','neutral_a','source','source_null'}
    if set(manifest['numerical']) != set(IDS) or any(set(v) != expected_categories for v in manifest['numerical'].values()):
        raise ValueError('engineering checks incomplete')
    if any(not item['engineering_pass'] or item['rows'] != 64 or item['failures'] / item['rows'] > .01 for categories in manifest['numerical'].values() for item in categories.values()):
        raise ValueError('engineering numerical gate failed')
    if manifest.get('old_confirmatory_stop_lifted') is not False or manifest.get('condition_names') != list(CONDITIONS):
        raise ValueError('engineering identity mismatch')
    if set(manifest['files']) != set(IDS) or any(set(v) != {'scores','rows','language'} for v in manifest['files'].values()):
        raise ValueError('engineering payloads incomplete')
    verify_ref(manifest['stage_receipt'])
    receipt = validate_receipt(manifest['stage_receipt']['path'])
    if receipt['stage'] != 'readout-causal-engineering': raise ValueError('wrong engineering receipt')
    ready_path = Path(path).parent/'extraction-ready.json'
    if not any(Path(x['path']).resolve() == ready_path.resolve() and x['sha256'] == sha(ready_path) for x in receipt['outputs']):
        raise ValueError('engineering ready receipt mismatch')
    ready = load(ready_path)
    flattened = [manifest['files'][mid][kind] for mid in IDS for kind in ('scores','rows','language')]
    baseline=manifest.get('baseline_checks',{})
    if set(baseline)!=set(IDS) or any(x!={'scheduled_baseline_rows_compared':160,'candidate_rows_compared':320,'bitwise_mismatches':0} for x in baseline.values()):
        raise ValueError('scheduled baseline or candidate reference incomplete')
    if ready.get('status') != 'all-models-complete' or ready.get('operator_version')!=NUMERICAL_OPERATOR or ready.get('run_id') != manifest['run_id'] or ready.get('files') != flattened or ready.get('numerical') != manifest['numerical'] or ready.get('baseline_checks')!=baseline:
        raise ValueError('engineering ready mismatch')
    for item in flattened:
        local = dict(item, path=str(Path(path).parent/item['path']))
        verify_ref(local)
    for mid in IDS:
        with (Path(path).parent/(mid.lower()+'-rows.jsonl')).open(encoding='utf8') as f:
            rows = [json.loads(line) for line in f]
        if len(rows) != 32 * 19 or numerical_summary(rows) != manifest['numerical'][mid]:
            raise ValueError('engineering numerical evidence mismatch')
    return manifest


def validate_registration(path, digest):
    checked(path, digest)
    reg = load(path)
    if reg.get('schema') != 'readout-causal-registration-v01' or reg.get('operator_version') != NUMERICAL_OPERATOR or reg.get('model_ids') != list(IDS) or reg.get('condition_names') != list(CONDITIONS) or reg.get('old_confirmatory_stop_lifted') is not False:
        raise ValueError('invalid registration')
    if reg.get('group_count') != {'engineering':32,'holdout':600}.get(reg.get('mode')) or reg.get('batch_size') != 16 or reg.get('workers') != 8 or set(reg.get('models',{})) != set(IDS):
        raise ValueError('invalid stage size or model set')
    for item in reg['sources'].values(): verify_ref(item)
    expected = {'plan':PLAN_SHA, 'freeze':FREEZE_SHA, 'scope':SCOPE_SHA, 'lock':LOCK_SHA, 'calibration':CAL_SHA, 'old_probe_evidence':CHECKS_SHA,'numerical_plan':NUMERICAL_PLAN_SHA,'numerical_freeze':NUMERICAL_FREEZE_SHA,'numerical_amendment':NUMERICAL_AMENDMENT_SHA,'numerical_scope':NUMERICAL_SCOPE_SHA,'old_engineering':OLD_ENGINEERING_SHA}
    if any(reg['sources'][k]['sha256'] != v for k,v in expected.items()) or reg['calibration'] != reg['sources']['calibration']:
        raise ValueError('frozen source mismatch')
    comparison=load(reg['sources']['reference_comparison']['path'])
    if comparison.get('operator_version')!=NUMERICAL_OPERATOR or comparison.get('same_candidate_and_record_bytes') is not True or comparison['references'][0]['sha256']!=reg['sources']['numerical_reference']['sha256'] or any(comparison[k]!=0 for k in ('random_seed_mismatches','random_direction_hash_mismatches','nearest_vs_saved_mismatch_rows','category_failures')):
        raise ValueError('invalid original-environment reference')
    for item in comparison['references']:verify_ref(item)
    if reg['sources']['package_manifest']['sha256'] != sha(HERE/'package-manifest.json'):
        raise ValueError('package binding mismatch')
    verify_ref(reg['groups'])
    lock = load(reg['sources']['lock']['path'])
    if reg['sources']['previous_fingerprint']['sha256'] != lock['fingerprint']['sha256']:
        raise ValueError('historical fingerprint binding mismatch')
    from fingerprint import stable_hash
    current, previous = load(reg['sources']['fingerprint']['path']), load(reg['sources']['previous_fingerprint']['path'])
    if any(stable_hash(x['stable']) != x['stable_sha256'] for x in (current,previous)) or current['stable_sha256'] != reg['runtime_fingerprint_sha256'] or current['stable']['package_manifest_sha256'] != reg['sources']['package_manifest']['sha256']:
        raise ValueError('runtime fingerprint binding mismatch')
    before, after = dict(previous['stable']), dict(current['stable'])
    before.pop('package_manifest_sha256'); after.pop('package_manifest_sha256')
    if before != after: raise ValueError('runtime changed beyond package')
    locked = {(m['arm'],m['seed']):m for m in lock['models']}
    calibration = load(reg['calibration']['path'])
    pinned = {(p['arm'],p['training_seed'],p['site']+'-'+p['target']):p for p in calibration['probes']}
    for mid in IDS:
        arm, seed = mid.split('-'); model = reg['models'][mid]
        if (model['arm'], model['training_seed']) != (arm, int(seed)) or set(model['probes']) != set(SITES):
            raise ValueError('model identity mismatch')
        for ref in (model['weights'],model['train_receipt'],*model['probes'].values()): verify_ref(ref)
        old = locked[(arm,int(seed))]
        if model['weights']['sha256'] != old['weights']['sha256'] or model['train_receipt']['sha256'] != old['train_receipt']['sha256'] or any(not refs_equal(model['probes'][name],pinned[(arm,int(seed),name)]) for name in SITES):
            raise ValueError('adapter or probe binding mismatch')
    if reg['mode'] == 'holdout':
        verify_ref(reg['data_report']); verify_ref(reg['engineering_manifest'])
        engineering = validate_engineering(reg['engineering_manifest']['path'])
        engineering_models = {m['model_id']:m for m in engineering['models']}
        if engineering['calibration']['sha256'] != reg['calibration']['sha256'] or engineering['sources']['package_manifest']['sha256'] != reg['sources']['package_manifest']['sha256'] or set(engineering_models) != set(IDS) or any(engineering_models[mid]['adapter'] != reg['models'][mid]['weights'] for mid in IDS):
            raise ValueError('engineering provenance mismatch')
    elif reg['mode'] != 'engineering': raise ValueError('invalid mode')
    return reg


def preflight(path, digest):
    from stage import verify_package
    from preflight import verify_model
    from render_views import configure_fonts
    reg = validate_registration(path,digest); verify_package()
    verify_model(reg['runtime']['model']); configure_fonts(reg['runtime']['fonts'])
    out = Path(reg['runtime']['run_dir'])
    if out.exists(): raise FileExistsError(out)
    free = shutil.disk_usage(out.parent).free
    if free < reg['min_free_bytes']: raise OSError('insufficient disk')
    return reg


def load_runtime(reg, mid):
    import torch
    from model import attach_lora
    from score_a0 import load_original
    from score_helpers import check_weight
    from stage import validate_receipt
    item = reg['models'][mid]
    model, processor, prompt = load_original(reg['runtime']['model'])
    weight = item['weights']; receipt = validate_receipt(item['train_receipt']['path'])
    saved = torch.load(weight['path'], map_location='cpu', weights_only=True)
    check_weight(saved,item['training_seed'],weight['sha256'],receipt,weight['path'],item['arm'])
    attach_lora(model); own = dict(model.named_parameters())
    if set(saved['state']) != {n for n,p in own.items() if p.requires_grad}: raise ValueError('LoRA parameter mismatch')
    for name, value in saved['state'].items(): own[name].data.copy_(value.to(own[name].device))
    model.eval()
    return model,processor,prompt


def validate_payloads(paths, groups, mid):
    """Check complete keyed output at the model boundary, including the class-crossing batch."""
    with paths[1].open(encoding='utf8') as f: rows=[json.loads(line) for line in f]
    with paths[0].open(encoding='utf8', newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames != ['index','logit_a','logit_b','score']: raise ValueError('score header mismatch')
        scores=list(reader)
    if len(rows) != len(groups)*19 or len(scores) != len(rows): raise ValueError('incomplete payload rows')
    arm, seed = mid.split('-'); expected=[]
    for start in range(0,len(groups),16):
        batch=groups[start:start+16]
        for condition in CONDITIONS:
            for position, group in enumerate(batch): expected.append((condition,group,start//16,position))
    for i, (row, score, (condition,group,batch,position)) in enumerate(zip(rows,scores,expected)):
        if (row['index'],row['model_id'],row['arm'],row['training_seed'],row['condition'],row['source_group_id'],row['label'],row['batch_index'],row['position']) != (i,mid,arm,int(seed),condition,group['source_group_id'],group['label'],batch,position):
            raise ValueError('row identity or order mismatch')
        if row['batch_offset'] != position or row['prompt_token_position'] != row['prompt_physical_last_position'] or row['prompt_token_position'] < 0 or row['hook_layer_calls'] != 1 or row['hook_norm_calls'] != 1:
            raise ValueError('actual token or hook evidence mismatch')
        a,b,s=(float(score[k]) for k in ('logit_a','logit_b','score'))
        if int(score['index']) != i or not np.isfinite([a,b,s]).all() or b-a != s:
            raise ValueError('invalid score payload')
    return numerical_summary(rows)


def execute(reg):
    if os.environ.get('GPU_WORKFLOW_LOCKED') != '1': raise PermissionError('GPU lock required')
    import torch
    from causal_views import Prepare
    mode = reg['mode']; out = Path(reg['runtime']['run_dir'])
    groups = read_groups(reg['groups']['path'], mode, reg['data_report']['path'] if reg['data_report'] else None)
    if len(groups) != reg['group_count']: raise ValueError('group count mismatch')
    cal = load(reg['calibration']['path']); numerical = {}; files = []; baseline_checks={}
    if mode == 'engineering':
        oldpath=Path(reg['sources']['old_engineering']['path']); old=load(oldpath)
        refdoc=load(reg['sources']['numerical_reference']['path'])
        if [g['source_group_id'] for g in groups]!=refdoc['groups']:raise ValueError('reference group order mismatch')
        refmodels={x['model_id']:x for x in refdoc['models']}
        from numerical_reference import DEFINITIONS
    for mid in IDS:
        item = reg['models'][mid]; runtime = load_runtime(reg,mid)
        probes = []
        for name in ('layer-8-source','layer-8-assertion'):
            with np.load(item['probes'][name]['path'], allow_pickle=False) as z: probes.append({k:z[k] for k in z.files})
        operator = Operator(*probes)
        if operator.v.shape[1] != 2048: raise ValueError('real model hidden dimension mismatch')
        baseline_ref=candidate_ref=None
        if mode=='engineering':
            oldfiles=old['files'][mid]; oldrows=[json.loads(s) for s in (oldpath.parent/oldfiles['rows']['path']).read_text(encoding='utf8').splitlines()]
            for kind in ('rows','language','scores'):
                oldfile=oldfiles[kind];verify_ref(dict(oldfile,path=str(oldpath.parent/oldfile['path'])))
            oldscores=[None]*len(oldrows)
            with (oldpath.parent/oldfiles['scores']['path']).open(encoding='utf8',newline='') as f:
                for row in csv.DictReader(f):
                    i=int(row['index'])
                    if oldrows[i]['condition'].startswith('baseline_'):
                        oldscores[i]=[float(row['logit_a']),float(row['logit_b'])]
            baseline_ref={'rows':{(r['source_group_id'],r['condition']):r for r in oldrows},
                          'states':np.load(oldpath.parent/oldfiles['language']['path'],mmap_mode='r',allow_pickle=False),'scores':oldscores}
            refitem=refmodels[mid]; bitsref=refitem['files'][0];verify_ref(bitsref)
            bits=np.load(bitsref['path'],mmap_mode='r',allow_pickle=False)
            if bits.shape!=(32,10,2048) or bits.dtype.str!='<u2':raise ValueError('reference candidate shape mismatch')
            candidate_ref={(g['source_group_id'],definition[0]):bits[i,j] for i,g in enumerate(groups) for j,definition in enumerate(DEFINITIONS)}
        with Prepare(reg['runtime']['fonts'],runtime[1],runtime[2],'cuda') as prepare:
            paths = extract_model(runtime[0], prepare, groups, operator, item['arm'],item['training_seed'],cal['models'][mid]['gS'],cal['models'][mid]['gA'],out,baseline_reference=baseline_ref,candidate_reference=candidate_ref)
        if mode=='engineering':baseline_checks[mid]={'scheduled_baseline_rows_compared':len(groups)*5,'candidate_rows_compared':len(groups)*10,'bitwise_mismatches':0}
        numerical[mid] = validate_payloads(paths,groups,mid)
        for path in paths:
            ref = reference(path); ref['path'] = path.name
            if path.suffix == '.npy':
                a=np.load(path,mmap_mode='r',allow_pickle=False)
                if a.shape != (len(groups)*19,2,2048) or a.dtype.str != '<u2': raise ValueError('language shape mismatch')
                ref.update(shape=list(a.shape),dtype='<u2',logical_dtype='bfloat16',vector_names=['layer-8','final-norm'])
            files.append(ref)
        del runtime, operator; gc.collect(); torch.cuda.empty_cache()
    result = {'status':'all-models-complete','run_id':reg['run_id'], 'files':files, 'numerical':numerical,'baseline_checks':baseline_checks,'operator_version':NUMERICAL_OPERATOR}
    write_json_new(out/'extraction-ready.json',result)


def run(path, digest, mode):
    import fcntl
    from stage import run as stage_run, validate_receipt
    reg=preflight(path,digest)
    if reg['mode'] != mode: raise ValueError('stage mode mismatch')
    out=Path(reg['runtime']['run_dir'])
    with open(GPU_LOCK,'a') as lock:
        fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            out.mkdir(); stages=out/'stages'; stages.mkdir()
            receipt=stages/'extraction.receipt.json'
            spec={'stage':'readout-causal-'+mode,'receipt':str(receipt),'outputs':[str(out/'extraction-ready.json')],
                  'prerequisites':[{'path':v['train_receipt']['path'],'sha256':v['train_receipt']['sha256']} for v in reg['models'].values()],
                  'asset_roots':[reg['runtime']['model'],reg['runtime']['fonts']],
                  'command':[sys.executable,str(HERE/'causal_run.py'),'_execute','--registration',str(Path(path).resolve()),'--registration-sha256',digest],
                  'fingerprint':{'model':reg['runtime']['model'],'fonts':reg['runtime']['fonts'],'baseline':reg['sources']['fingerprint']['path'],
                                 'observed_output':str(stages/'fingerprint.json'),'stable_sha256':reg['runtime_fingerprint_sha256']}}
            sp=stages/'extraction.spec.json'; write_json_new(sp,spec); os.environ['GPU_WORKFLOW_LOCKED']='1'
            try: rc=stage_run(sp)
            finally: os.environ.pop('GPU_WORKFLOW_LOCKED',None)
            if rc: raise RuntimeError('stage failed; no completion manifest')
            rec=validate_receipt(receipt); ready=load(out/'extraction-ready.json')
            if rec['stage'] != 'readout-causal-'+mode or ready['operator_version']!=NUMERICAL_OPERATOR or ready['run_id'] != reg['run_id'] or len(ready['files']) != 27:
                raise ValueError('stage completion mismatch')
            for item in ready['files']: verify_ref(dict(item,path=str(out/item['path'])))
            gate = all(item['engineering_pass'] for cats in ready['numerical'].values() for item in cats.values())
            names={'layer-8-source':'layer8_source','layer-8-assertion':'layer8_assertion','final-norm-source':'final_source','final-norm-assertion':'final_assertion'}
            model_entries=[{'model_id':mid,'arm':reg['models'][mid]['arm'],'seed':reg['models'][mid]['training_seed'],
                            'adapter':reg['models'][mid]['weights'],'train_receipt':reg['models'][mid]['train_receipt'],
                            'probes':{names[k]:v for k,v in reg['models'][mid]['probes'].items()}} for mid in IDS]
            payloads={mid:{kind:ready['files'][i*3+j] for j,kind in enumerate(('scores','rows','language'))} for i,mid in enumerate(IDS)}
            manifest={'schema':'readout-causal-features-v01','complete':True,'run_id':reg['run_id'],'mode':mode,'operator_version':NUMERICAL_OPERATOR,
                      'group_count':reg['group_count'],'condition_names':list(CONDITIONS),'model_ids':list(IDS),
                      'groups':reg['groups'],'models':model_entries,'calibration':reg['calibration'],'sources':reg['sources'],
                      'files':payloads,'numerical':ready['numerical'],'baseline_checks':ready['baseline_checks'],'engineering_gate_pass':gate if mode == 'engineering' else None,
                      'data_report':reg['data_report'],'engineering_manifest':reg['engineering_manifest'],
                      'registration':reference(path),'stage_receipt':reference(receipt),'stage_receipts':[reference(receipt)], 'old_confirmatory_stop_lifted':False}
            write_json_new(out/'feature-manifest.json',manifest)
            return manifest
        finally: fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


def main():
    parser=argparse.ArgumentParser(description=__doc__); sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('register'); p.add_argument('--config',required=True); p.add_argument('--out',required=True)
    for name in ('preflight','run-engineering','run-holdout','_execute'):
        p=sub.add_parser(name); p.add_argument('--registration',required=True); p.add_argument('--registration-sha256',required=True)
    a=parser.parse_args()
    if a.action == 'register': print(json.dumps({'run_id':register(a.config,a.out)['run_id'],'sha256':sha(a.out)}))
    elif a.action == 'preflight': print(json.dumps({'run_id':preflight(a.registration,a.registration_sha256)['run_id']}))
    elif a.action == '_execute': execute(validate_registration(a.registration,a.registration_sha256))
    else: print(json.dumps({'run_id':run(a.registration,a.registration_sha256,a.action[4:])['run_id'],'complete':True}))


if __name__ == '__main__': main()
