"""Compare diagnostic clean runs by identity without reading labels."""
import argparse, csv, json, math
from pathlib import Path
from score_helpers import sha, bit_equal, load_json, write_json_new, fixed_ids
FIELDS=('id','view','logit_a','logit_b','score','batch_index','batch_len','position')

def read_run(path, ids, batch, shifted=False):
    expected=ids[batch//2:]+ids[:batch//2] if shifted else ids
    if len(set(ids))!=len(ids): raise ValueError('Duplicate IDs')
    with (Path(path)/'scores.csv').open(encoding='utf8',newline='') as f:
        reader=csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or ()): raise ValueError('Missing required columns')
        rows=[{key:row[key] for key in FIELDS} for row in reader]
    if len(rows)!=len(expected) or [r['id'] for r in rows]!=expected: raise ValueError('Identity or order mismatch')
    for i,row in enumerate(rows):
        if row['view']!='clean' or tuple(int(row[k]) for k in ('batch_index','batch_len','position'))!=(i//batch,min(batch,len(rows)-i//batch*batch),i%batch): raise ValueError('Invalid view or batch position')
        a,b,s=(float(row[k]) for k in ('logit_a','logit_b','score'))
        if not all(map(math.isfinite,(a,b,s))) or s!=b-a: raise ValueError('Invalid logits or score')
    return rows

def checked_run(path,ids,batch,shifted=False):
    path=Path(path); meta=load_json(path/'metadata.json')
    if meta.get('exit_status')!='ok' or meta.get('purpose')!='val-diagnostic-only' or meta.get('batch_size')!=batch or meta.get('views')!='clean' or meta.get('rows')!=len(ids) or meta.get('scores_sha256')!=sha(path/'scores.csv'): raise ValueError('Invalid diagnostic metadata')
    for key in ('stable_fingerprint_sha256','package_sha256','manifest_sha256','scores_sha256'):
        value=meta.get(key)
        if not isinstance(value,str) or len(value)!=64 or any(c not in '0123456789abcdef' for c in value): raise ValueError('Invalid metadata hash: '+key)
    adapter=meta.get('no_adapter'); weight=meta.get('weights_sha256')
    if adapter is True:
        if weight is not None: raise ValueError('Invalid no-adapter metadata')
    elif adapter is not False or not isinstance(weight,str) or len(weight)!=64 or any(c not in '0123456789abcdef' for c in weight): raise ValueError('Invalid weight metadata')
    rows=read_run(path,ids,batch,shifted)
    return rows,meta

def compare(reference,comparison,ids,reference_batch,comparison_batch,shifted=False):
    a,ma=checked_run(reference,ids,reference_batch); b,mb=checked_run(comparison,ids,comparison_batch,shifted)
    for key in ('weights_sha256','no_adapter','manifest_sha256','stable_fingerprint_sha256','package_sha256'):
        if ma.get(key)!=mb.get(key): raise ValueError('Run configuration mismatch: '+key)
    lookup={(r['id'],r['view']):r for r in b}; deltas=[]; equal=True
    for row in a:
        other=lookup[row['id'],row['view']]
        equal=equal and all(bit_equal(row[k],other[k]) for k in ('logit_a','logit_b'))
        deltas.append({'id':row['id'],'view':row['view'],**{'delta_'+k:float(other[k])-float(row[k]) for k in ('logit_a','logit_b','score')}})
    return {'reference':{'metadata_sha256':sha(Path(reference)/'metadata.json'),'scores_sha256':ma['scores_sha256'],'batch_size':reference_batch,'identity_ok':True},'comparison':{'metadata_sha256':sha(Path(comparison)/'metadata.json'),'scores_sha256':mb['scores_sha256'],'batch_size':comparison_batch,'shifted':shifted,'identity_ok':True},'logits_bitwise_equal':equal,'differences':deltas}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ids',required=True,type=Path); p.add_argument('--reference',required=True,type=Path); p.add_argument('--comparison',required=True,type=Path)
    p.add_argument('--reference-batch',required=True,type=int,choices=(16,32,64)); p.add_argument('--comparison-batch',required=True,type=int,choices=(16,32,64)); p.add_argument('--shifted',action='store_true'); p.add_argument('--out',required=True,type=Path)
    a=p.parse_args(); ids=load_json(a.ids)
    if ids != fixed_ids(): raise ValueError('Expected frozen validation order')
    write_json_new(a.out,compare(a.reference,a.comparison,ids,a.reference_batch,a.comparison_batch,a.shifted))
if __name__=='__main__': main()
