"""Shared scoring validation and file contracts; no model imports at module load."""
import csv, hashlib, json, math, struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEEDS = (20261111, 20261112, 20261113)
FORMAL_FIELDS = ('run_id','arm','seed','pipeline','split','image_id','label','view','logit_a','logit_b','score','status','batch_index','batch_len','position')
DIAG_FIELDS = ('id',)+FORMAL_FIELDS

def sha(path):
    with Path(path).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def fixed_ids(path=None):
    target = Path(path) if path is not None else (HERE / 'val-ids.json')
    if target.exists():
        ids = load_json(target)
    else:
        import gzip
        manifest_gz = HERE.parents[1] / 'results' / 'manifests' / 't1_val.jsonl.gz'
        with gzip.open(manifest_gz, 'rt', encoding='utf-8') as f:
            ids = [json.loads(line)['id'] for line in f if line.strip()]
    if not isinstance(ids, list) or len(ids)!=1000 or len(set(ids))!=1000: raise ValueError('Invalid frozen val IDs')
    return ids

def check_weight(saved, seed, digest, receipt, weight_path, arm="C"):
    if seed not in SEEDS or saved.get('arm') != arm or arm not in ('C','T','N') or saved.get('seed') != seed or saved.get('steps') != 1250 or 'step' in saved:
        raise ValueError('Formal weight metadata mismatch')
    if receipt.get('exit_code') != 0 or receipt.get('status') != 'ok' or receipt.get('stage') != 'train':
        raise ValueError('Training receipt failed')
    outputs=receipt.get('outputs')
    if isinstance(outputs,dict):
        refs=[{'path':k,'sha256':v} for k,v in outputs.items()]
    elif isinstance(outputs,list): refs=outputs
    else: raise ValueError('Training receipt outputs missing')
    target=Path(weight_path).resolve()
    if not any(isinstance(x,dict) and isinstance(x.get('path'),str) and Path(x['path']).resolve()==target and x.get('sha256')==digest for x in refs):
        raise ValueError('Training receipt does not bind weights')

def check_formal_config(seed, batch, decision, registration):
    if seed not in SEEDS or batch not in (16,32,64) or decision.get('batch_star') != batch: raise ValueError('Invalid formal seed or B*')
    for k in ('stable_fingerprint_sha256', 'package_sha256'):
        v=registration.get(k)
        if not isinstance(v,str) or len(v)!=64 or any(c not in '0123456789abcdef' for c in v): raise ValueError('Invalid registration '+k)

def bit_equal(a,b): return struct.pack('!d',float(a)) == struct.pack('!d',float(b))

def finite_score(a,b,s):
    a,b,s=map(float,(a,b,s))
    return all(map(math.isfinite,(a,b,s))) and s==b-a

def write_json_new(path, data):
    with Path(path).open('x', encoding='utf8') as f: json.dump(data,f,indent=2,allow_nan=False)

def validate_formal_csv(path, ids, seed, batch, run_id, arm="C"):
    with Path(path).open(encoding='utf8',newline='') as f:
        reader=csv.DictReader(f)
        if list(reader.fieldnames or []) != list(FORMAL_FIELDS): raise ValueError('Formal columns mismatch')
        rows=list(reader)
    if len(rows)!=len(ids): raise ValueError('Formal row count')
    for i,(row,identity) in enumerate(zip(rows,ids)):
        expected={'run_id':run_id,'arm':arm,'seed':str(seed),'pipeline':'direct','split':'val','image_id':identity,'view':'clean','status':'ok', 'batch_index':str(i//batch),'batch_len':str(min(batch,len(ids)-i//batch*batch)),'position':str(i%batch)}
        if any(row[k]!=v for k,v in expected.items()) or not finite_score(row['logit_a'],row['logit_b'],row['score']): raise ValueError('Invalid formal row')
    return rows


def check_fingerprint(path, registration=None):
    from fingerprint import stable_hash
    fingerprint=load_json(path)
    stable=fingerprint['stable']; digest=stable_hash(stable)
    if fingerprint.get('stable_sha256') != digest: raise ValueError('Invalid fingerprint')
    package=stable.get('package_manifest_sha256')
    if package != sha(HERE/'package-manifest.json'): raise ValueError('Package fingerprint mismatch')
    if registration is not None and (registration.get('stable_fingerprint_sha256')!=digest or registration.get('package_sha256')!=package): raise ValueError('Fingerprint registration mismatch')
    return digest,package
