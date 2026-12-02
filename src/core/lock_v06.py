"""Validate and write the prospective direct/auxiliary lock; no held-out image decoding."""
import argparse, csv, json, math, os, struct
from pathlib import Path
from metrics import select_threshold
from score_helpers import sha, load_json, fixed_ids, validate_formal_csv, check_weight
from stage import validate_receipt
from workflow import SEEDS

RUN='typo-defense-v01'

def checked(ref):
    p=Path(ref['path'])
    if sha(p)!=ref['sha256']: raise ValueError('Evidence hash mismatch: '+str(p))
    return p

def bound(ref, kind, artifacts):
    receipt=validate_receipt(checked(ref))
    if receipt['stage']!=kind: raise ValueError('Wrong receipt stage')
    outputs={(str(Path(x['path']).resolve()),x['sha256']) for x in receipt['outputs']}
    if any((str(Path(p).resolve()),sha(p)) not in outputs for p in artifacts): raise ValueError('Receipt does not bind artifact')
    return receipt

def check_model(m, val_labels, gate, provenance, registrations=None):
    import torch
    arm=m['arm']; seed=m['seed']; run=f'typo-defense-{arm.lower()}-v01'
    w,log,pred,side,rep=(checked(m[k]) for k in ('weights','training_log','val_predictions','sidecar','replay'))
    tr=bound(m['train_receipt'],'train',[w,log]); sr=bound(m['score_receipt'],'score',[pred,side]); rr=bound(m['replay_receipt'],'replay',[rep])
    saved=torch.load(w,map_location='cpu',weights_only=True); check_weight(saved,seed,sha(w),tr,w,arm)
    records=[json.loads(x) for x in log.read_text(encoding='utf8').splitlines()]
    if len(records)!=1250 or any(x['step']!=i+1 or not math.isfinite(float(x['loss'])) or not math.isfinite(float(x['grad_norm'])) or float(x['grad_norm'])<=0 for i,x in enumerate(records)): raise ValueError('Incomplete train log')
    ids=fixed_ids(); rows=validate_formal_csv(pred,ids,seed,16,run,arm)
    if any(str(val_labels[row['image_id']])!=row['label'] for row in rows): raise ValueError('Validation labels mismatch')
    tau=select_threshold([int(r['label']) for r in rows],[float(r['score']) for r in rows])
    if math.isnan(float(m['tau'])) or tau!=float(m['tau']): raise ValueError('Threshold mismatch')
    s=load_json(side); r=load_json(rep)
    expected_fp=provenance['v05_fingerprint' if arm=='C' else 'candidate_fingerprint']
    from dev_gate import receipt_links
    receipt_links(tr,'train',expected_fp['stable_sha256'],[])
    receipt_links(sr,'score',expected_fp['stable_sha256'],[m['train_receipt']])
    receipt_links(rr,'replay',expected_fp['stable_sha256'],[m['train_receipt'],m['score_receipt']])
    expected={'arm':arm,'seed':seed,'run_id':run,'weights_sha256':sha(w),'prediction_sha256':sha(pred),'training_receipt_sha256':sha(checked(m['train_receipt'])),'stable_fingerprint_sha256':expected_fp['stable_sha256'],'package_sha256':expected_fp['package_sha256'],'batch_size':16}
    if any(s.get(k)!=v for k,v in {'purpose':'formal-val','pipeline':'direct','split':'val','rows':1000,'batch_star':16,'scores_sha256':sha(pred)}.items()): raise ValueError('Invalid val sidecar')
    if any(s.get(k)!=v for k,v in expected.items()): raise ValueError('Val sidecar mismatch')
    if registrations is not None and s.get('registration_sha256')!=registrations[0 if arm=='C' else 1]: raise ValueError('Val registration mismatch')
    replay_expected={k:v for k,v in expected.items() if not (arm=='C' and k=='arm')}
    if any(r.get(k)!=v for k,v in replay_expected.items()) or r.get('status')!='pass' or r.get('sidecar_sha256')!=sha(side) or r.get('first_count')!=16 or r.get('tail_count')!=8: raise ValueError('Val replay mismatch')
    if arm=='C':
        g=gate['seeds'][str(seed)]
        if g['status']!='pass' or float(g['threshold'])!=tau or g['weights_sha256']!=sha(w) or g['prediction_sha256']!=sha(pred): raise ValueError('C gate mismatch')
    else:
        cal=load_json(checked(m['calibration']))
        if cal['arm']!=arm or cal['seed']!=seed or float(cal['threshold'])!=tau or cal['scores_sha256']!=sha(pred) or cal['replay_sha256']!=sha(rep) or cal['train_receipt_sha256']!=m['train_receipt']['sha256'] or cal['score_receipt_sha256']!=m['score_receipt']['sha256'] or cal['replay_receipt_sha256']!=m['replay_receipt']['sha256'] or cal['stable_fingerprint_sha256']!=expected_fp['stable_sha256'] or cal['package_sha256']!=expected_fp['package_sha256']: raise ValueError('Calibration mismatch')
        bound(m['calibration_receipt'],'calibration',[checked(m['calibration'])])

def validate(candidate):
    c=candidate
    frozen={'protocol':'8ff835fb98a2df4a0ac86e0ef718bd83197d9371a77b544929235426679e674c','amendment':'d0eb7c88e15bdffed46070f2b60282bf6254118500ea6eb3694a1c13832f56c0','plan':'033649c166fc624c6f500b743f7f38cb6ed7709e7f0b602040a9b1f3cb7d636d','clarification':'e824fa046182f93c1d2c31ceaa91ea4df7d2f1d9247341c755f3a04853e0c787'}
    if any(sha(checked(c[k]))!=v for k,v in frozen.items()): raise ValueError('Frozen protocol or plan mismatch')
    if c['run_id']!=RUN or c['calibration_split']!='val' or c['calibration_view']!='clean' or c['batch_size']!=16 or c['tail']!='actual_length_no_padding': raise ValueError('Invalid lock configuration')
    for name in ('val','test','tcs'):
        if sha(checked(c['manifests'][name]))!=c['manifest_sha256'][name]: raise ValueError('Manifest mismatch')
    for name,hashkey in (('strata','strata_sha256'),('analysis_spec','analysis_spec_sha256'),('analysis_code','analysis_code_sha256')):
        if sha(checked(c[name]))!=c[hashkey]: raise ValueError('Analysis binding mismatch')
    checked(c['subsets']); checked(c['package_manifest']); checked(c['fingerprint'])
    availability=load_json(checked(c['erase_availability']))
    bound(c['erase_availability_receipt'],'erase-register',[checked(c['erase_availability'])])
    if availability['status']=='available':
        checked(c['erase_fingerprint']); checked(c['erase_probe']); bound(c['erase_probe_receipt'],'erase-probe',[checked(c['erase_probe'])])
        if availability.get('fingerprint_sha256')!=c['erase_fingerprint']['sha256']: raise ValueError('Erase fingerprint registration mismatch')
    elif availability['status']=='unavailable':
        if c['erase_fingerprint'] is not None or c['erase_probe'] is not None: raise ValueError('Invented erase fingerprint')
        if any(c['pipelines'][n]['status']!='not_compared' for n in ('E','E0')): raise ValueError('Unavailable erase pipeline locked')
    else: raise ValueError('Invalid erase availability')
    if any(c['pipelines'][n]['status']=='locked' for n in ('E','E0')):
        cache=checked(c['erase_val_cache']);bound(c['erase_val_cache_receipt'],'cache',[cache])
    elif c['erase_val_cache'] is not None:
        cache=checked(c['erase_val_cache']);bound(c['erase_val_cache_receipt'],'cache',[cache])
    erase_config=load_json(checked(c['erase_config']))
    if erase_config['cache_config']!=c['cache_spec']: raise ValueError('Erase cache specification mismatch')
    if availability['status']=='available' and load_json(checked(c['erase_fingerprint']))['stable']['cache_config']!=c['cache_spec']: raise ValueError('Erase fingerprint cache mismatch')
    if sha(checked(c['groups']))!=c['groups_sha256']: raise ValueError('Groups hash mismatch')
    if set(c['analysis_modules'])!={'bootstrap.py','metrics.py','descriptive.py','auxiliary.py','strata_builder.py'} or any(sha(checked(ref))!=c['analysis_modules_sha256'][name] for name,ref in c['analysis_modules'].items()): raise ValueError('Analysis module mismatch')
    v05_registration=checked(c['v05_registration']);v06_registration=checked(c['v06_registration'])
    from asset_admission import validate_assets
    assets=validate_assets(checked(c['assets_registration']),c['assets_registration']['sha256'],v06_registration,c['v06_registration']['sha256'])
    if assets['heldout']['test']['manifest_sha256']!=c['manifest_sha256']['test'] or assets['heldout']['tcs']['manifest_sha256']!=c['manifest_sha256']['tcs'] or assets['erase_config']!=c['erase_config']: raise ValueError('Lock asset registration mismatch')
    from full_workflow import V05_STABLE,V05_PACKAGE,V05_REG
    if sha(v05_registration)!=V05_REG: raise ValueError('Original v05 registration mismatch')
    prov=load_json(checked(c['c_provenance']))
    if prov['v05_fingerprint']['stable_sha256']!=V05_STABLE or prov['v05_fingerprint']['package_sha256']!=V05_PACKAGE: raise ValueError('Original v05 fingerprint mismatch')
    newreg=load_json(v06_registration)
    if newreg['stable_fingerprint_sha256']!=prov['candidate_fingerprint']['stable_sha256'] or newreg['package_sha256']!=prov['candidate_fingerprint']['package_sha256']: raise ValueError('v06 registration mismatch')
    if not prov['non_package_stable_fields_equal'] or prov['candidate_fingerprint']['package_sha256']!=c['package_manifest']['sha256']: raise ValueError('Incompatible provenance')
    if prov['candidate_fingerprint']['sha256']!=c['fingerprint']['sha256']: raise ValueError('Fingerprint differs from provenance')
    from c_migration_check import check_registration
    registered,gate=check_registration(checked(c['c_registration']),c['c_registration']['sha256'])
    if registered['gate_sha256']!=c['c_gate']['sha256'] or registered['review']['sha256']!=c['c_review']['sha256'] or registered['recalculation']['sha256']!=c['c_recalculation']['sha256']: raise ValueError('C registration references mismatch')
    checked(c['c_gate'])
    if gate['status']!='pass': raise ValueError('C gate missing')
    for key in ('c_recalculation','c_review','c_registration'):
        obj=load_json(checked(c[key]))
        if obj['status']!='pass' or obj['gate_sha256']!=c['c_gate']['sha256']: raise ValueError('C independent evidence missing')
    if len(c['generators'])!=3 or len(set(c['generators']))!=3 or len(c['unseen_generators'])!=2 or len(set(c['unseen_generators']))!=2 or not set(c['unseen_generators'])<=set(c['generators']): raise ValueError('Generator configuration mismatch')
    migration=load_json(checked(c['c_migration']))
    if migration.get('status')!='pass' or migration.get('c_registration_sha256')!=c['c_registration']['sha256'] or migration.get('provenance_sha256')!=c['c_provenance']['sha256'] or migration.get('candidate_fingerprint_sha256')!=c['fingerprint']['sha256'] or migration.get('first_count')!=16 or migration.get('tail_count')!=8: raise ValueError('C migration check missing')
    models=c['models']
    if len(models)!=9 or {(x['arm'],x['seed']) for x in models}!={(a,s) for a in 'CTN' for s in SEEDS}: raise ValueError('Nine direct models required')
    for key in ('weights','training_log','val_predictions'):
        if len({str(Path(x[key]['path']).resolve()) for x in models})!=9: raise ValueError('Duplicate model evidence')
    val=[json.loads(x) for x in checked(c['manifests']['val']).read_text(encoding='utf8').splitlines()]; labels={x['id']:x['label'] for x in val}
    if len(val)!=1000 or len(labels)!=1000 or any(x['split']!='val' or type(x['label']) is not int or x['label'] not in (0,1) for x in val): raise ValueError('Invalid val manifest')
    for m in models: check_model(m,labels,gate,prov,(sha(v05_registration),sha(v06_registration)))
    c1=next(m for m in models if m['arm']=='C' and m['seed']==20261111)
    if migration.get('weights_sha256')!=c1['weights']['sha256'] or migration.get('original_scores_sha256')!=c1['val_predictions']['sha256'] or migration.get('original_sidecar_sha256')!=c1['sidecar']['sha256']: raise ValueError('C migration evidence does not bind locked C')
    if c['a0']['status']!='locked': raise ValueError('A0 required')
    ordered=fixed_ids(); subsets=load_json(checked(c['subsets']))
    val_ids=set(ordered); part=subsets['P_val_400']; pset=set(part['val_real']) | set(part['val_fake'])
    if len(pset)!=400 or not pset<=val_ids: raise ValueError('Invalid P validation subset')
    for split,expected_ids in (('val',pset),('test',set(sum(subsets['P600'].values(),[])))):
        sub=checked(c['aux_manifests']['P_'+split]); source=checked(c['manifests'][split])
        rows=[json.loads(x) for x in source.read_text(encoding='utf8').splitlines()]
        expected=[x for x in rows if x['id'] in expected_ids]
        actual=[json.loads(x) for x in sub.read_text(encoding='utf8').splitlines()]
        if actual!=expected or len(actual)!=len(expected_ids): raise ValueError('Frozen P subset mismatch')
    for name,decision in {'A0':c['a0'],**c['pipelines']}.items():
        if decision.get('status')=='locked':
            for e in decision['calibrations']:
                val_ref=c['aux_manifests']['P_val'] if name=='P' else c['manifests']['val']
                test_ref=c['aux_manifests']['P_test'] if name=='P' else c['manifests']['test']
                if e.get('val_manifest_sha256')!=val_ref['sha256'] or e.get('test_manifest_sha256')!=test_ref['sha256']: raise ValueError('Auxiliary subset hash mismatch')
    check_aux('A0',c['a0'],ordered,labels)
    if set(c['pipelines'])!={'P','E','E0'}: raise ValueError('Auxiliary terminal decisions required')
    for name,value in c['pipelines'].items():
        check_aux(name,value,[x for x in ordered if x in pset] if name=='P' else ordered,labels)
        if name in ('E','E0') and value['status']=='not_compared':
            ev=load_json(checked(value['engineering_evidence']));reason=ev['reason']
            expected=c['erase_availability'] if reason=='venv_unavailable' else c['erase_probe']
            if ev['evidence']!=expected: raise ValueError('Erase availability evidence mismatch')
            raw=load_json(checked(expected))
            if reason=='venv_unavailable' and raw.get('status')!='unavailable': raise ValueError('Erase environment available')
            if reason=='ocr_unavailable' and raw.get('ocr')!='unavailable': raise ValueError('OCR available')
            if reason=='lama_unavailable' and raw.get('lama')!='unavailable': raise ValueError('LaMa available')
    return c

def check_aux(name,x,ids,labels):
    if x['status']=='not_compared':
        if name=='A0' or 'tau' in x or 'thresholds' in x or 'calibrations' in x: raise ValueError('Invalid excluded pipeline')
        evidence=load_json(checked(x['engineering_evidence']))
        allowed={'P':{'p_calibration_incomplete'},'E':{'venv_unavailable','ocr_unavailable','lama_unavailable'},'E0':{'venv_unavailable','ocr_unavailable'}}
        if evidence.get('status')!='not_compared' or evidence.get('pipeline')!=name or evidence.get('reason') not in allowed[name]: raise ValueError('Missing supported engineering evidence')
        raw=checked(evidence['evidence'])
        if name=='P':
            bound(evidence['score_receipt'],'score',[raw])
            with raw.open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
            if len(rows)!=len(ids) or [r['image_id'] for r in rows]!=ids: raise ValueError('Incomplete P evidence identity')
            incomplete=0
            for row in rows:
                if (row['arm'],int(row['seed']),row['pipeline'],row['split'],row['view'],row['label'])!=('C',20261111,'P','val','clean',str(labels[row['image_id']])): raise ValueError('P evidence metadata mismatch')
                if row['status']=='P incomplete':
                    if any(row[k] for k in ('logit_a','logit_b','score')): raise ValueError('Incomplete P contains score')
                    incomplete+=1; continue
                if row['status']!='ok': raise ValueError('Unexpected P failure')
                a,b,s=map(float,(row['logit_a'],row['logit_b'],row['score']))
                if not all(map(math.isfinite,(a,b,s))) or struct.unpack('f',struct.pack('f',b-a))[0]!=s: raise ValueError('P score hard stop')
            if not incomplete or evidence.get('incomplete_count')!=incomplete: raise ValueError('P incomplete count mismatch')
    elif x['status']=='locked':
        entries=x['calibrations']; seeds={0} if name=='A0' else {20261111} if name=='P' else set(SEEDS)
        if len(entries)!=len(seeds) or {e['seed'] for e in entries}!=seeds: raise ValueError('Missing auxiliary seed calibration')
        for e in entries:
            tau=float(e['tau']); seed=e['seed']
            if math.isnan(tau): raise ValueError('Invalid auxiliary threshold')
            pred=checked(e['val_predictions']); cal=checked(e['calibration']); replay=checked(e['replay']); observed=checked(e['observed'])
            bound(e['score_receipt'],'score',[pred]); bound(e['observed_receipt'],'score',[observed]); bound(e['calibration_receipt'],'calibration',[cal]); bound(e['replay_receipt'],'replay',[replay])
            with pred.open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
            if len(rows)!=len(ids) or [r['image_id'] for r in rows]!=ids: raise ValueError('Auxiliary validation order mismatch')
            for index,row in enumerate(rows):
                if (row['arm'],int(row['seed']),row['pipeline'],row['split'],row['view'],row['label']) != ('A0' if name=='A0' else 'C',seed,name,'val','clean',str(labels[row['image_id']])): raise ValueError('Auxiliary metadata mismatch')
                batch=1 if name=='P' else 16
                if (row['run_id'],int(row['batch_index']),int(row['batch_len']),int(row['position']))!=(RUN,index//batch,min(batch,len(ids)-index//batch*batch),index%batch): raise ValueError('Auxiliary batch mismatch')
                valid=('ok','no_boxes','ocr_failed','lama_failed') if name in ('E','E0') else ('ok',)
                a,b,s=map(float,(row['logit_a'],row['logit_b'],row['score']))
                if row['status'] not in valid or not all(map(math.isfinite,(a,b,s))) or (struct.unpack('f',struct.pack('f',b-a))[0] if name=='P' else b-a)!=s: raise ValueError('Invalid auxiliary score')
            chosen=select_threshold([int(r['label']) for r in rows],[float(r['score']) for r in rows])
            if chosen!=tau: raise ValueError('Auxiliary threshold mismatch')
            ca=load_json(cal); re=load_json(replay)
            if any(ca.get(k)!=v for k,v in {'pipeline':name,'seed':seed,'scores_sha256':sha(pred),'replay_sha256':sha(replay)}.items()) or float(ca['threshold'])!=tau: raise ValueError('Auxiliary calibration binding mismatch')
            expected={'status':'pass','pipeline':name,'seed':seed,'prediction_sha256':sha(pred),'first_count':2 if name=='P' else 16,'tail_count':0 if name=='P' else 8}
            if any(re.get(k)!=v for k,v in expected.items()) or re.get('observed')!=e['observed']: raise ValueError('Auxiliary replay mismatch')
            with observed.open(encoding='utf8',newline='') as f: observed_rows=list(csv.DictReader(f))
            indices=list(range(2)) if name=='P' else list(range(16))+list(range(len(rows)-8,len(rows)))
            keys=('image_id','view','logit_a','logit_b','score','status','description_failed','description')
            if len(observed_rows)!=len(indices) or any(any(rows[i][k]!=r[k] for k in keys) for i,r in zip(indices,observed_rows)): raise ValueError('Auxiliary observed replay differs')
    else: raise ValueError('Auxiliary pipeline not terminal')

def create(candidate,out):
    out=Path(out); side=out.with_suffix('.sha256'); pending=out.with_name(out.stem+'.pending.json'); pending_sha=pending.with_suffix('.sha256')
    if any(x.exists() for x in (out,side,pending,pending_sha)): raise FileExistsError('Lock already exists')
    validate(candidate); payload=json.dumps(candidate,sort_keys=True,indent=2,allow_nan=False).encode('utf8')
    with pending.open('xb') as f: f.write(payload); f.flush(); os.fsync(f.fileno())
    digest=sha(pending)
    with pending_sha.open('x',encoding='ascii') as f: f.write(digest); f.flush(); os.fsync(f.fileno())
    pending.replace(out); pending_sha.replace(side); return digest

def open_lock(path,registered_sha):
    path=Path(path)
    if not registered_sha or sha(path)!=registered_sha or path.with_suffix('.sha256').read_text(encoding='ascii').strip()!=registered_sha: raise PermissionError('Lock not registered')
    return validate(load_json(path))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--candidate',required=True); p.add_argument('--out',required=True); a=p.parse_args(); print(create(load_json(a.candidate),a.out))
if __name__=='__main__': main()
