"""Shared auxiliary score, calibration and replay functions."""
import csv, hashlib, json, math, struct
from pathlib import Path
from score_helpers import FORMAL_FIELDS, finite_score, sha, write_json_new
from metrics import select_threshold
FIELDS=FORMAL_FIELDS+('description_failed','description','source_group_id','generator','tau','pred')

def valid_p(a,b,s):
    a,b,s=map(float,(a,b,s))
    return all(map(math.isfinite,(a,b,s))) and s==struct.unpack('f',struct.pack('f',b-a))[0]

def pixel_hash(image): return hashlib.sha256(image.tobytes()).hexdigest()

def score_items(items, scorer, pipeline, seed, split, out, threshold=None, batch=16):
    if pipeline not in ('A0','E','E0','P') or batch != (1 if pipeline=='P' else 16): raise ValueError('Invalid auxiliary configuration')
    if split not in ('val','test'): raise ValueError('Unsupported split')
    if split=='test' and (threshold is None or math.isnan(float(threshold))):raise ValueError('Test requires locked threshold')
    if split=='val' and threshold is not None:raise ValueError('Validation must not contain threshold')
    seen=set(); total=0; pending=[]
    with Path(out).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS);w.writeheader()
        def flush():
            nonlocal total
            if not pending:return
            values=scorer([x[2] for x in pending])
            if len(values)!=len(pending): raise ValueError('Score count mismatch')
            for pos,((row,view,_),v) in enumerate(zip(pending,values)):
                if pipeline=='P':
                    status=v['status']; fail=v['description_failed']; description=v['description']; a=v['logit_a']; b=v['logit_b']; s=v['score']
                    if status not in ('ok','P incomplete'): raise ValueError('Invalid P status')
                    if status=='P incomplete' and (a is not None or b is not None or s is not None): raise ValueError('Invalid incomplete')
                else: a,b,s=v;status='ok';fail='';description=''
                if status=='ok' and not (valid_p(a,b,s) if pipeline=='P' else finite_score(a,b,s)):raise ValueError('Nonfinite or inconsistent score')
                w.writerow(dict(run_id='typo-defense-v01',arm='A0' if pipeline=='A0' else 'C',seed=seed,pipeline=pipeline,split=split,image_id=row['id'],label=row['label'],view=view,logit_a=a,logit_b=b,score=s,status=status,batch_index=total//batch,batch_len=len(pending),position=pos,description_failed=fail,description=description,source_group_id=row.get('source_group_id',''),generator=row.get('generator',''),tau='' if threshold is None else threshold,pred='' if threshold is None or status!='ok' else int(float(s)>float(threshold))))
                total+=1
            pending.clear()
        for row,view,image in items:
            key=(row['id'],view)
            if key in seen:raise ValueError('Duplicate identity/view')
            seen.add(key);pending.append((row,view,image))
            if len(pending)==batch:flush()
        flush()
    return total

def calibrate(path, pipeline, seed, replay, out):
    with Path(path).open(encoding='utf8',newline='') as f: rows=list(csv.DictReader(f))
    if not rows or any(r['status']!='ok' or r['split']!='val' or r['pipeline']!=pipeline or int(r['seed'])!=seed or r['view']!='clean' or not (valid_p(r['logit_a'],r['logit_b'],r['score']) if pipeline=='P' else finite_score(r['logit_a'],r['logit_b'],r['score'])) for r in rows): raise ValueError('Incomplete or invalid calibration')
    if len({r['image_id'] for r in rows})!=len(rows):raise ValueError('Duplicate calibration identity')
    threshold=select_threshold([int(r['label']) for r in rows],[float(r['score']) for r in rows])
    # Infinity is a valid threshold under the frozen rule; JSON stores it as a string.
    t=threshold if math.isfinite(threshold) else ('inf' if threshold>0 else '-inf')
    write_json_new(out,dict(pipeline=pipeline,seed=seed,threshold=t,scores_sha256=sha(path),replay_sha256=sha(replay)))
    return threshold

def replay(expected, observed, pipeline, seed, out):
    with Path(expected).open(encoding='utf8',newline='') as f: a=list(csv.DictReader(f))
    with Path(observed).open(encoding='utf8',newline='') as f: b=list(csv.DictReader(f))
    indices=list(range(min(2,len(a)))) if pipeline=='P' else list(range(min(16,len(a))))+list(range(max(16,len(a)-((len(a)%16) or 16)),len(a)))
    # Replayed scorer output must be provided in original row order, including dialogue status.
    keys=('image_id','view','logit_a','logit_b','score','status','description_failed','description')
    if len(b)!=len(indices) or any(any(a[i][k]!=r[k] for k in keys) for i,r in zip(indices,b)):raise ValueError('Replay mismatch')
    write_json_new(out,dict(status='pass',pipeline=pipeline,seed=seed,prediction_sha256=sha(expected),observed={'path':str(Path(observed).resolve()),'sha256':sha(observed)},first_count=min(2,len(a)) if pipeline=='P' else min(16,len(a)),tail_count=0 if pipeline=='P' else len(indices)-min(16,len(a))))
