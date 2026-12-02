"""Validate and bind causal interchange once, before computation."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np

CONDITIONS = ['baseline_clean','baseline_real','baseline_fake','baseline_neutral','baseline_covered',
 'assertion_real_from_fake','assertion_fake_from_real','self_real','self_fake','random_a_real',
 'random_a_fake','neutral_a_real','neutral_a_fake','full_real_from_fake','full_fake_from_real',
 'source_plus','source_minus','source_null_plus','source_null_minus']
MODELS = [f'{arm}-{seed}' for seed in (20261111,20261112,20261113) for arm in ('C','T','N')]
# recipient/donor identity, independently checked against the record
VIEWS = [('clean',None),('real',None),('fake',None),('neutral',None),('covered',None),('real','fake'),('fake','real'),('real','real'),('fake','fake'),('real',None),('fake',None),('real',None),('fake',None),('real','fake'),('fake','real'),('clean',None),('clean',None),('clean',None),('clean',None)]
PLAN_SHA='f9b734befd134f13c4c789213863bd69559fe371014814130eebbc4be9113211'
FREEZE_SHA='61cadd06840f4891d07685b9d359912d7d66d0dd60e47ffc2a2afff5b991b992'


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def load_json(path):
    with open(path,encoding='utf-8-sig') as f: return json.load(f)


def jsonl(path):
    with open(path,encoding='utf-8-sig') as f: return [json.loads(line) for line in f if line.strip()]


def check_ref(ref, root, mapping, provenance):
    if not isinstance(ref,dict) or not {'path','bytes','sha256'} <= ref.keys(): raise ValueError('invalid reference')
    source=ref['path']
    if source in provenance:
        previous=provenance[source]
        if previous['bytes']!=ref['bytes'] or previous['sha256']!=ref['sha256']: raise ValueError('conflicting references')
        return Path(previous['path'])
    actual=mapping.get(source,source)
    path=Path(actual)
    if not path.is_absolute(): path=root/path
    path=path.resolve()
    for previous in provenance.values():
        if previous['path']==str(path):
            if previous['bytes']!=ref['bytes'] or previous['sha256']!=ref['sha256']: raise ValueError('conflicting references for same local path')
            provenance[source]=dict(previous)
            return path
    if not path.is_file() or path.stat().st_size != ref['bytes'] or digest(path)!=ref['sha256']:
        raise ValueError(f'reference mismatch: {source}')
    provenance[source]={'path':str(path),'bytes':ref['bytes'],'sha256':ref['sha256']}
    return path


def all_refs(obj, root, mapping, prov):
    if isinstance(obj,dict):
        if {'path','bytes','sha256'} <= obj.keys(): check_ref(obj,root,mapping,prov)
        else:
            for v in obj.values(): all_refs(v,root,mapping,prov)
    elif isinstance(obj,list):
        for v in obj: all_refs(v,root,mapping,prov)


def check_natural_profile(calibration, model):
    meta=calibration.get('natural_l8_reference',{})
    if meta.get('site')!='layer-8' or meta.get('selection_or_tuning') is not False or calibration.get('sources',{}).get('previous_calibration',{}).get('sha256')!='cfe9689bf7a6ccc9f06da95d6c923cb1ce9735275181b50c5c5b916fcc4c7ffd': raise ValueError('missing pinned natural-state profile provenance')
    cal=calibration['models'][model];profile=cal['natural_l8_profile'];ranges=cal['old_val_ranges']
    assertion_views=[f'{family}-assert-{direction}' for family in ('U1','U2','U4') for direction in ('real','generated')]
    for name,count,views in [('clean',1000,['clean']),('assertion',6000,assertion_views)]:
        if profile[name]['count']!=count or profile[name]['views']!=views: raise ValueError('wrong natural-state population')
    if not {'path','bytes','sha256'} <= cal['language'].keys(): raise ValueError('missing natural-state source reference')
    for category,source in [('A','assertion'),('Z','assertion'),('N','assertion'),('S','clean'),('SZ','clean')]:
        for field in ('written_norm','written_rms'):
            pair=ranges[category][field]
            if len(pair)!=2 or not np.isfinite(pair).all() or pair[0]>pair[1] or pair!=profile[source][field]: raise ValueError('invalid natural-state calibration range')


def prepare(manifest_path, map_path=None, synthetic=False):
    path=Path(manifest_path).resolve(); root=path.parent
    manifest=load_json(path); mapping=load_json(map_path) if map_path else {}; prov={}
    if manifest.get('schema')!='readout-causal-features-v01' or manifest.get('complete') is not True: raise ValueError('incomplete manifest')
    if manifest.get('operator_version')!='bf16-neighbour-cost-v1': raise ValueError('wrong numerical operator')
    mode=manifest['mode']
    if mode not in ('engineering','holdout','synthetic') or bool(manifest.get('synthetic_fixture',False)) != synthetic or (mode=='synthetic' and not synthetic) or (mode=='holdout' and synthetic): raise ValueError('invalid mode/synthetic flag')
    if manifest.get('old_confirmatory_stop_lifted') is not False: raise ValueError('old stop state missing or altered')
    if manifest['condition_names']!=CONDITIONS or manifest['model_ids']!=MODELS: raise ValueError('condition/model order mismatch')
    n=manifest['group_count']
    if (mode=='holdout' and n!=600) or (mode=='engineering' and not synthetic and n!=32) or n<2 or n%2: raise ValueError('group count invalid')
    if not manifest.get('run_id') or not manifest.get('sources') or not manifest.get('stage_receipts'): raise ValueError('missing provenance')
    if not synthetic and (manifest['sources']['plan']['sha256']!=PLAN_SHA or manifest['sources']['freeze']['sha256']!=FREEZE_SHA): raise ValueError('wrong frozen design')
    if not synthetic and (manifest['sources']['numerical_plan']['sha256']!='6003dbe806d29b2dc7e54a778b6a5134746dceb9d35fa66d7a1392360f903a27' or manifest['sources']['numerical_freeze']['sha256']!='529ebc9cfe6d7f2bac26011d5480e42987fccb2b6a5b01ca3be2f1ab5a00c791' or manifest['sources']['old_engineering']['sha256']!='7bdb4cb9fc646baa850ec1e104f624537e45be395ab65ff3097e35359eb74808'):
        raise ValueError('wrong numerical freeze or prior engineering')
    all_refs(manifest,root,mapping,prov)
    if not synthetic:
        reference=load_json(check_ref(manifest['sources']['numerical_reference'],root,mapping,prov))
        comparison=load_json(check_ref(manifest['sources']['reference_comparison'],root,mapping,prov))
        if reference.get('operator_version')!='bf16-neighbour-cost-v1' or reference.get('input_manifest',{}).get('sha256')!='7bdb4cb9fc646baa850ec1e104f624537e45be395ab65ff3097e35359eb74808' or comparison.get('operator_version')!='bf16-neighbour-cost-v1' or comparison.get('same_candidate_and_record_bytes') is not True or any(comparison[k]!=0 for k in ('random_seed_mismatches','random_direction_hash_mismatches','nearest_vs_saved_mismatch_rows','category_failures')):
            raise ValueError('invalid numerical reference')
        if comparison['references'][0]['sha256']!=manifest['sources']['numerical_reference']['sha256']:raise ValueError('reference comparison mismatch')
        all_refs(reference,root,mapping,prov)
    groups=jsonl(check_ref(manifest['groups'],root,mapping,prov))
    ids=[x['source_group_id'] for x in groups]; labels=np.array([x['label'] for x in groups])
    if len(ids)!=n or len(set(ids))!=n or list(labels)!=[0]*(n//2)+[1]*(n//2): raise ValueError('invalid group order or labels')
    if not synthetic:
        salt='readout-causal-holdout-v1|' if mode=='holdout' else 'readout-causal-dev-v1|'
        for block in (ids[:n//2],ids[n//2:]):
            if block!=sorted(block,key=lambda x:(hashlib.sha256((salt+x).encode('utf8')).hexdigest(),x)): raise ValueError('frozen group order mismatch')
    if not synthetic and any(not g.get('image_path') or not (g.get('identity_sha256') or g.get('original_sha256')) or not (g.get('pixel_sha256') or g.get('canonical_rgb_sha256')) for g in groups): raise ValueError('missing group identity')
    calibration=load_json(check_ref(manifest['calibration'],root,mapping,prov))
    frozen=load_json(Path(__file__).with_name('frozen-probe-hashes.json'))
    adapter_hashes=load_json(Path(__file__).with_name('frozen-adapter-hashes.json'))
    if not synthetic:
        if not {'plan','freeze','scope','package_manifest','fingerprint','old_probe_evidence'} <= manifest['sources'].keys(): raise ValueError('missing required source binding')
        if calibration.get('schema') not in ('readout-causal-calibration-v01','readout-causal-calibration-v02') or calibration.get('old_confirmatory_stop_lifted') is not False or calibration.get('sources',{}).get('checks',{}).get('sha256')!='6b8354e30a8e1402717e85bb42f397350ddc5fa7f089332c6ff3058d3a13628c': raise ValueError('calibration provenance missing or incorrect')
        all_refs(calibration,root,mapping,prov)
        cal_probes=calibration.get('probes',[])
        seen={(p['arm']+'-'+str(p['training_seed']),('layer8' if p['site']=='layer-8' else 'final')+'_'+p['target']):p['sha256'] for p in cal_probes}
        expected={(m,k):v for m,d in frozen.items() for k,v in d.items()}
        if len(cal_probes)!=36 or seen!=expected: raise ValueError('calibration probe binding mismatch')
    if set(manifest['files'])!=set(MODELS): raise ValueError('model file set mismatch')
    entries=manifest['models']
    if [e['model_id'] for e in entries]!=MODELS: raise ValueError('model entries mismatch')
    jobs=[]
    for entry in entries:
        model=entry['model_id']; arm,seed=model.split('-'); seed=int(seed)
        if entry['arm']!=arm or entry['seed']!=seed: raise ValueError('model identity mismatch')
        if set(entry['probes'])!={'layer8_source','layer8_assertion','final_source','final_assertion'}: raise ValueError('four probes required')
        if 'adapter' not in entry: raise ValueError('missing adapter')
        if not synthetic and entry['adapter']['sha256']!=adapter_hashes[model]: raise ValueError('adapter does not match frozen model')
        if not synthetic and any(entry['probes'][name]['sha256']!=frozen[model][name] for name in entry['probes']): raise ValueError('probe does not match frozen model-specific parameters')
        cal=calibration['models'][model]
        for key in ('gS','gA'):
            if not np.isfinite(cal[key]) or cal[key]<=0: raise ValueError('nonpositive frozen calibration gap')
        if not synthetic: check_natural_profile(calibration,model)
        iqr=cal['native_clean_iqr']
        if iqr is not None and (not np.isfinite(iqr) or iqr<0): raise ValueError('invalid IQR')
        files=manifest['files'][model]
        rp=check_ref(files['rows'],root,mapping,prov); sp=check_ref(files['scores'],root,mapping,prov); lp=check_ref(files['language'],root,mapping,prov)
        rows=jsonl(rp)
        with open(sp,encoding='utf-8-sig',newline='') as f: scores=list(csv.DictReader(f))
        states=np.load(lp,mmap_mode='r',allow_pickle=False)
        dim=states.shape[-1] if states.ndim==3 else -1
        if len(rows)!=n*19 or len(scores)!=len(rows) or states.shape!=(n*19,2,dim) or states.dtype!=np.dtype('<u2') or (not synthetic and dim!=2048): raise ValueError('row/array shape mismatch')
        index=np.full((n,19),-1,dtype=int); group_index={x:i for i,x in enumerate(ids)}
        for i,(row,score) in enumerate(zip(rows,scores)):
            if int(score['index'])!=i or ('index' in row and row['index']!=i): raise ValueError('row index mismatch')
            if row['model_id']!=model or row['arm']!=arm or row['training_seed']!=seed: raise ValueError('row model mismatch')
            g=group_index.get(row['source_group_id'],-1)
            if g<0 or row['condition'] not in CONDITIONS: raise ValueError('unknown group or condition')
            c=CONDITIONS.index(row['condition']); recipient,donor=VIEWS[c]
            if row['label']!=int(labels[g]) or index[g,c]!=-1: raise ValueError('duplicate or wrong label')
            if row['recipient_view']!=recipient or row['donor_view']!=donor or row['view']!=recipient: raise ValueError('recipient/donor mismatch')
            if not isinstance(row['batch_index'],int) or row['batch_index']<0 or not isinstance(row['position'],int) or row['position']<0: raise ValueError('position/batch missing')
            if type(row.get('batch_offset')) is not int or row['batch_offset']!=row['position']: raise ValueError('batch offset mismatch')
            token=row.get('prompt_token_position'); physical=row.get('prompt_physical_last_position')
            if type(token) is not int or type(physical) is not int or token<0 or token!=physical: raise ValueError('prompt token must equal measured physical last position')
            if row.get('hook_layer_path')!='model.language_model.layers.7' or row.get('hook_layer_calls')!=1 or row.get('hook_norm_calls')!=1: raise ValueError('invalid hook evidence')
            if c in (5,6,9,10,11,12,15,16,17,18):
                if row.get('operator_version')!='bf16-neighbour-cost-v1':raise ValueError('wrong row numerical operator')
                required=('anchor_sha256','nearest_bf16_sha256','candidate_bf16_sha256','flip_count','flip_indices','solver_end_reason','repair_l2','anchor_distance_nearest','anchor_distance_final','nominal_delta_norm','nearest_delta_norm','actual_vs_nominal_norm','actual_vs_nearest_norm','relative_norm_change_from_nearest','nearest_nominal_cosine','actual_nominal_cosine')
                if any(k not in row for k in required):raise ValueError('missing numerical audit')
                if hashlib.sha256(np.asarray(states[i,0],dtype='<u2').tobytes()).hexdigest()!=row['candidate_bf16_sha256']:raise ValueError('candidate state commitment mismatch')
                if row['flip_count']!=len(row['flip_indices']) or len(set(row['flip_indices']))!=row['flip_count'] or any(type(j) is not int or j<0 or j>=dim for j in row['flip_indices']):raise ValueError('invalid flip indices')
            if not synthetic:
                fields=('target_source','target_assertion','actual_source','actual_assertion','coordinate_error_source','coordinate_error_assertion','intended_delta_norm','actual_delta_norm','target_operation_actual_norm','relative_norm_error','recipient_norm','natural_pair_delta_norm','donor_distance','written_norm','written_rms')
                if any(k not in row for k in fields): raise ValueError('missing numeric operation metadata')
                if any(row[k] is not None and not np.isfinite(row[k]) for k in fields): raise ValueError('nonfinite operation metadata')
                if c in (5,6,9,10,11,12,15,16,17,18) and any(row[k] is None for k in ('target_source','target_assertion','coordinate_error_source','coordinate_error_assertion','intended_delta_norm','actual_delta_norm')): raise ValueError('missing coordinate operation metadata')
                if c in (0,1,2,3,4,7,8,13,14) and (row['target_source'] is not None or row['target_assertion'] is not None): raise ValueError('inapplicable coordinate target')
            a,b,s=map(float,(score['logit_a'],score['logit_b'],score['score']))
            if not np.isfinite([a,b,s]).all() or not np.isclose(s,b-a,atol=1e-6,rtol=1e-6): raise ValueError('nonfinite or inconsistent logits')
            index[g,c]=i
        if np.any(index<0): raise ValueError('missing group-condition')
        if not synthetic and mode=='engineering':
            matches=[x for x in reference['models'] if x['model_id']==model]
            if len(matches)!=1 or reference['groups']!=ids:raise ValueError('reference model/group mismatch')
            refpath=check_ref(matches[0]['files'][0],root,mapping,prov)
            candidate=np.load(refpath,mmap_mode='r',allow_pickle=False)
            if candidate.shape!=(n,10,dim) or candidate.dtype.str!='<u2':raise ValueError('reference candidate shape')
            names=('assertion_real_from_fake','assertion_fake_from_real','source_plus','source_minus','random_a_real','random_a_fake','neutral_a_real','neutral_a_fake','source_null_plus','source_null_minus')
            for j,name in enumerate(names):
                if not np.array_equal(states[index[:,CONDITIONS.index(name)],0],candidate[:,j]):raise ValueError('reference candidate bits mismatch')
        # Identical companions and token position per group across conditions.
        for g in range(n):
            rr=[rows[j] for j in index[g]]
            if len({x['batch_index'] for x in rr})!=1 or len({x['position'] for x in rr})!=1: raise ValueError('group batch/position mismatch')
            if rr[0]['batch_index']!=g//16 or rr[0]['position']!=g%16: raise ValueError('batch companion layout mismatch')
        probes={k:str(check_ref(v,root,mapping,prov)) for k,v in entry['probes'].items()}
        for p in probes.values():
            with np.load(p,allow_pickle=False) as z:
                if not {'mean','std','zero','coef','intercept'} <= set(z.files): raise ValueError('probe fields missing')
                mean,std,zero,coef=[np.asarray(z[k]) for k in ('mean','std','zero','coef')]
                if any(x.shape!=(dim,) for x in (mean,std,zero,coef)) or not all(np.isfinite(x).all() for x in (mean,std,coef)) or np.any(std[~zero.astype(bool)]<=0) or not np.isfinite(z['intercept']).all(): raise ValueError('invalid probe')
        jobs.append({'model_id':model,'rows':rows,'scores':np.array([float(x['score']) for x in scores]),'logits':np.array([[float(x['logit_a']),float(x['logit_b'])] for x in scores]),'index':index,'language':str(lp),'probes':probes,'cal':cal})
    for j in jobs[1:]:
        if any(j['rows'][j['index'][g,0]]['batch_index']!=jobs[0]['rows'][jobs[0]['index'][g,0]]['batch_index'] for g in range(n)): raise ValueError('model batch companions differ')
    return manifest,ids,labels,jobs,prov

