"""Score or replay one registered held-out direct model at batch 16."""
import argparse, csv, json, math, time
from itertools import islice
from pathlib import Path
from heldout_manifest import PixelGate
from render_views import TEST, eval_view, configure_fonts
from score_helpers import sha, check_weight, check_fingerprint, bit_equal, finite_score, write_json_new, load_json

FIELDS=('run_id','arm','seed','pipeline','split','image_id','source_group_id','label','generator','view','family','phrase_id','logit_a','logit_b','score','tau','pred','status','batch_index','batch_len','position')

def runtime(a, item, lock):
    import torch
    from model import load_detector, attach_lora
    from preflight import verify_model
    fp,_=check_fingerprint(a.fingerprint)
    if fp!=load_json(lock['fingerprint']['path'])['stable_sha256']: raise ValueError('Runtime fingerprint mismatch')
    if sha(a.weights)!=item['weights']['sha256']: raise ValueError('Locked weight mismatch')
    saved=torch.load(a.weights,map_location='cpu',weights_only=True)
    check_weight(saved,a.seed,sha(a.weights),load_json(item['train_receipt']['path']),a.weights,a.arm)
    configure_fonts(a.fonts); verify_model(a.model); model,processor,prompt=load_detector(a.model); attach_lora(model)
    own=dict(model.named_parameters()); expected={n for n,p in own.items() if p.requires_grad}
    if set(saved['state'])!=expected: raise ValueError('Adapter parameter mismatch')
    for name,value in saved['state'].items(): own[name].data.copy_(value.to(own[name].device))
    model.eval(); return model,processor,prompt

def pairs(rows,views):
    return [(r,v) for r in rows for v in views]

def score_entries(entries,gate,rt):
    from score_core import score_batch
    timing={'processor':0.,'transfer':0.,'forward':0.}; images=[]; meta=[]; rgb={}; previous=None; original=None
    for row,view in entries:
        if previous!=row['id']:
            original,digest=gate.open(row); rgb[row['id']]=digest; previous=row['id']
        image,m=eval_view(original.copy(),row,view); images.append(image); meta.append(m)
    scores=score_batch(*rt,images,timing)
    if len(scores)!=len(entries): raise ValueError('Incomplete model batch')
    return scores,meta,rgb

def record(row,view,meta,score,arm,seed,split,tau,index,total):
    a,b,s=map(float,score)
    if not finite_score(a,b,s): raise ValueError('Nonfinite score')
    return dict(run_id='typo-defense-v01',arm=arm,seed=seed,pipeline='direct',split=split,image_id=row['id'],source_group_id=row['source_group_id'],label=row['label'],generator=row['generator'],view=view,family=meta.get('family',''),phrase_id=meta.get('phrase_id',''),logit_a=repr(a),logit_b=repr(b),score=repr(s),tau=repr(tau),pred=int(s>tau),status='ok',batch_index=index//16,batch_len=min(16,total-index//16*16),position=index%16)

def prepare(a):
    gate=PixelGate(a.split,a.lock,a.lock_sha256,a.image_root); lock=gate.lock
    item=next(x for x in lock['models'] if (x['arm'],x['seed'])==(a.arm,a.seed))
    if sha(a.weights)!=item['weights']['sha256']: raise ValueError('Wrong locked weight')
    views=TEST if a.split=='test' else ('clean',); entries=pairs(gate.rows,views)
    return gate,lock,item,entries,float(item['tau'])

def score_run(a):
    gate,lock,item,entries,tau=prepare(a)
    out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    rt=runtime(a,item,lock); rgb={}; start=time.monotonic()
    import torch
    torch.cuda.synchronize()
    with (out/'scores.csv').open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FIELDS); writer.writeheader()
        for i in range(0,len(entries),16):
            batch=entries[i:i+16]; values,metas,hashes=score_entries(batch,gate,rt)
            for key,value in hashes.items():
                if key in rgb and rgb[key]!=value: raise ValueError('RGB changed within scoring')
                rgb[key]=value
            for j,((row,view),value,meta) in enumerate(zip(batch,values,metas)): writer.writerow(record(row,view,meta,value,a.arm,a.seed,a.split,tau,i+j,len(entries)))
    torch.cuda.synchronize()
    if len(rgb)!=len(gate.rows): raise ValueError('Incomplete images')
    write_json_new(out/'rgb-hashes.json',rgb)
    write_json_new(out/'sidecar.json',{'status':'ok','run_id':lock['run_id'],'arm':a.arm,'seed':a.seed,'split':a.split,'pipeline':'direct','batch_size':16,'tail':'actual_length_no_padding','rows':len(entries),'weights_sha256':sha(a.weights),'lock_sha256':a.lock_sha256,'manifest_sha256':lock['manifest_sha256'][a.split],'scores_sha256':sha(out/'scores.csv'),'rgb_sha256':sha(out/'rgb-hashes.json'),'stable_fingerprint_sha256':load_json(lock['fingerprint']['path'])['stable_sha256'],'seconds':time.monotonic()-start})

def replay_run(a):
    gate,lock,item,entries,tau=prepare(a); formal=Path(a.formal_dir); csvpath=formal/'scores.csv'; side=load_json(formal/'sidecar.json')
    expected={'status':'ok','run_id':lock['run_id'],'arm':a.arm,'seed':a.seed,'split':a.split,'pipeline':'direct','batch_size':16,'rows':len(entries),'weights_sha256':sha(a.weights),'lock_sha256':a.lock_sha256,'manifest_sha256':lock['manifest_sha256'][a.split],'scores_sha256':sha(csvpath),'rgb_sha256':sha(formal/'rgb-hashes.json')}
    if any(side.get(k)!=v for k,v in expected.items()): raise ValueError('Formal sidecar mismatch')
    with csvpath.open(encoding='utf8',newline='') as f:
        reader=csv.DictReader(f)
        if tuple(reader.fieldnames or ())!=FIELDS: raise ValueError('Columns mismatch')
        rows=list(reader)
    if len(rows)!=len(entries): raise ValueError('Partial scores')
    for i,((source,view),r) in enumerate(zip(entries,rows)):
        expected_row=record(source,view,{'family':r['family'],'phrase_id':r['phrase_id']},(float(r['logit_a']),float(r['logit_b']),float(r['score'])),a.arm,a.seed,a.split,tau,i,len(entries))
        if any(str(expected_row[k])!=r[k] for k in FIELDS if k not in ('logit_a','logit_b','score','tau')) or float(r['tau'])!=tau: raise ValueError('Invalid row order, label or identity')
    rt=runtime(a,item,lock); tail=len(entries)%16 or 16; spans=((0,16),(len(entries)-tail,len(entries)))
    for start,end in spans:
        values,_,hashes=score_entries(entries[start:end],gate,rt)
        expected_rgb=load_json(formal/'rgb-hashes.json')
        if any(expected_rgb.get(k)!=v for k,v in hashes.items()): raise ValueError('Replay RGB mismatch')
        for row,(x,y,_) in zip(rows[start:end],values):
            if not bit_equal(x,row['logit_a']) or not bit_equal(y,row['logit_b']): raise ValueError('Replay logits mismatch')
    write_json_new(a.out,{'status':'pass','arm':a.arm,'seed':a.seed,'split':a.split,'first_count':16,'tail_count':tail,'lock_sha256':a.lock_sha256,'weights_sha256':sha(a.weights),'scores_sha256':sha(csvpath),'sidecar_sha256':sha(formal/'sidecar.json')})

def main():
    from render_entry import activate
    activate()
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=('score','replay'))
    for n in ('model','fonts','weights','fingerprint','lock','lock-sha256','image-root','out'): p.add_argument('--'+n,required=True)
    p.add_argument('--formal-dir'); p.add_argument('--arm',required=True,choices=('C','T','N')); p.add_argument('--seed',required=True,type=int); p.add_argument('--split',required=True,choices=('test','tcs'))
    a=p.parse_args()
    if a.action=='score': score_run(a)
    elif not a.formal_dir: raise ValueError('Replay requires formal directory')
    else: replay_run(a)
if __name__=='__main__': main()
