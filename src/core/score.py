"""Score frozen validation images; never computes metrics."""
import argparse, csv, os, time, datetime, uuid
from itertools import islice
from pathlib import Path
from manifests import load_manifest, resolve_manifest_path, verify_images
from score_helpers import (HERE, DIAG_FIELDS, FORMAL_FIELDS, fixed_ids, load_json, sha,
                           check_weight, check_formal_config, check_fingerprint, finite_score, write_json_new)

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model',required=True); p.add_argument('--data-root',required=True); p.add_argument('--fonts',required=True)
    p.add_argument('--weights'); p.add_argument('--no-adapter',action='store_true'); p.add_argument('--old-weights')
    p.add_argument('--ids'); p.add_argument('--manifest',type=Path); p.add_argument('--batch-size',type=int,choices=(16,32,64),required=True)
    p.add_argument('--views',choices=('clean','smoke'),default='clean'); p.add_argument('--out',type=Path,required=True)
    p.add_argument('--formal-val',action='store_true'); p.add_argument('--seed',type=int)
    p.add_argument('--fingerprint',required=True); p.add_argument('--train-receipt'); p.add_argument('--registration'); p.add_argument('--decision')
    p.add_argument('--run-id'); p.add_argument('--arm',choices=('C','T','N'),default='C')
    return p

def validate_args(a):
    if a.no_adapter:
        if a.formal_val or a.weights or not a.old_weights or not a.registration or Path(a.old_weights).exists(): raise ValueError('no-adapter requires registered unavailable old weights and diagnostic mode')
        old=load_json(a.registration).get('old_c_weights',{})
        if not old.get('path') or Path(old['path']).resolve()!=Path(a.old_weights).resolve() or old.get('sha256')!='0cb7f1dc2dede4f50497bf92c13204ce1504db514d0c746ae19ad2c936f7c1e9': raise ValueError('Old C path/hash not registered')
    elif not a.weights or a.old_weights: raise ValueError('Provide weights, or no-adapter with unavailable old weights')
    if a.formal_val:
        if getattr(a,"arm","C") in ("T","N") and a.batch_size!=16: raise ValueError("T/N batch must be 16")
        if a.run_id!=f'typo-defense-{getattr(a, "arm", "C").lower()}-v01' or a.ids or a.views!='clean' or not all((a.train_receipt,a.registration,a.decision)): raise ValueError('Formal mode requires full clean val, receipt, registration and decision')
        check_formal_config(a.seed,a.batch_size,load_json(a.decision),load_json(a.registration))
    check_fingerprint(a.fingerprint,load_json(a.registration) if a.formal_val or a.no_adapter else None)
    if a.out.exists(): raise FileExistsError(a.out)

def select_rows(a):
    os.environ['TYPO_DATA_ROOT']=a.data_root
    all_rows=load_manifest('val', manifest_path=a.manifest, strict_pin=bool(a.formal_val)); index={r['id']:r for r in all_rows}
    if a.ids:
        ids=load_json(a.ids)
    elif a.formal_val or a.manifest is None:
        ids=fixed_ids()
    else:
        val_ids=fixed_ids()
        ids=val_ids if all(i in index for i in val_ids) else [r['id'] for r in all_rows]
    if not isinstance(ids,list) or not ids or len(set(ids))!=len(ids) or any(i not in index for i in ids): raise ValueError('IDs must be unique manifest identities')
    rows=[index[i] for i in ids]; verify_images(rows)
    return rows

def load_runtime(a):
    import torch
    from model import load_detector,attach_lora
    from render_views import configure_fonts
    from preflight import verify_model
    configure_fonts(a.fonts); verify_model(a.model)
    saved=None
    if not a.no_adapter:
        saved=torch.load(a.weights,map_location='cpu',weights_only=True)
        if a.formal_val: check_weight(saved,a.seed,sha(a.weights),load_json(a.train_receipt),a.weights,getattr(a,"arm","C"))
    model,processor,prompt=load_detector(a.model)
    if saved is not None:
        attach_lora(model); own=dict(model.named_parameters()); expected={n for n,p in own.items() if p.requires_grad}
        if set(saved['state'])!=expected: raise ValueError('Adapter mismatch')
        for name,value in saved['state'].items(): own[name].data.copy_(value.to(own[name].device))
    model.eval()
    return model,processor,prompt

def iter_scores(rows, views, batch_size, runtime, timing):
    from PIL import Image
    from render_views import eval_view
    from score_core import score_batch
    def inputs():
        for row in rows:
            with Image.open(row['image_path']) as im: image=im.convert('RGB')
            for view in views:
                rendered,_=eval_view(image,row,view)
                yield row,view,rendered
    iterator=iter(inputs()); batch_index=0
    while True:
        batch=list(islice(iterator,batch_size))
        if not batch: return
        values=score_batch(*runtime,[x[2] for x in batch],timing)
        if len(values)!=len(batch): raise ValueError('Scorer row count')
        for pos,((row,view,_),(a,b,s)) in enumerate(zip(batch,values)):
            if not finite_score(a,b,s): raise ValueError('Nonfinite or inconsistent score')
            yield row,view,a,b,s,batch_index,len(batch),pos
        batch_index+=1

def execute(a):
    if a.run_id is None: a.run_id='typo-defense-c-v01' if a.formal_val else 'typo-defense-diag-v01'
    if not a.formal_val and a.seed is None: a.seed=20261111
    started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(); run_uuid=str(uuid.uuid4()); a._started_utc=started_utc; a._run_uuid=run_uuid
    validate_args(a); rows=select_rows(a); runtime=load_runtime(a)
    import torch
    from render_views import SMOKE
    views=['clean'] if a.views=='clean' else SMOKE
    a.out.mkdir(parents=True); path=a.out/'scores.csv'
    timing={'processor':0.,'transfer':0.,'forward':0.}
    torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); start=time.perf_counter(); count=0
    with path.open('x',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=FORMAL_FIELDS if a.formal_val else DIAG_FIELDS); writer.writeheader()
        for row,view,x,y,s,bi,bl,pos in iter_scores(rows,views,a.batch_size,runtime,timing):
            common={'view':view,'label':row['label'],'logit_a':repr(x),'logit_b':repr(y),'score':repr(s),'batch_index':bi,'batch_len':bl,'position':pos}
            if a.formal_val: common.update(run_id=a.run_id,arm=getattr(a,'arm','C'),seed=a.seed,pipeline='direct',split='val',image_id=row['id'],status='ok')
            else: common.update(id=row['id'],run_id=a.run_id,arm='base' if a.no_adapter else 'C',seed=a.seed,pipeline='direct',split='val',image_id=row['id'],status='ok')
            writer.writerow(common); count+=1
    torch.cuda.synchronize(); elapsed=time.perf_counter()-start
    if a.formal_val and count!=1000: raise ValueError('Incomplete formal scoring')
    weight_hash=sha(a.weights) if a.weights else None
    fingerprint_hash, package_hash=check_fingerprint(a.fingerprint,load_json(a.registration) if a.formal_val or a.no_adapter else None)
    manifest_path = resolve_manifest_path('val', getattr(a, 'manifest', None))
    ids_ref_path = Path(a.ids) if a.ids else (HERE/'val-ids.json' if (HERE/'val-ids.json').exists() else manifest_path)
    meta={'exit_status':'ok','run_uuid':run_uuid,'started_utc':started_utc,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'purpose':'formal-val' if a.formal_val else 'val-diagnostic-only','batch_size':a.batch_size,'tail':'actual_length_no_padding','ids_sha256':sha(ids_ref_path),'weights_sha256':weight_hash,'manifest_sha256':sha(manifest_path),'views':a.views,'rows':count,'seconds':elapsed,'scores_sha256':sha(path),'prediction_sha256':sha(path),'timing':timing,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'total_memory_bytes':torch.cuda.get_device_properties(0).total_memory,'no_adapter':a.no_adapter,'seed':a.seed,'run_id':a.run_id,'stable_fingerprint_sha256':fingerprint_hash,'package_sha256':package_hash}
    if a.formal_val:
        reg=load_json(a.registration)
        meta.update(steps=1250,run_id=a.run_id,seed=a.seed,arm=getattr(a,'arm','C'),pipeline='direct',split='val',batch_star=a.batch_size,stable_fingerprint_sha256=reg['stable_fingerprint_sha256'],package_sha256=reg['package_sha256'],training_receipt_sha256=sha(a.train_receipt),registration_sha256=sha(a.registration),decision_sha256=sha(a.decision))
        write_json_new(a.out/'sidecar.json',meta)
    write_json_new(a.out/'metadata.json',meta)

def main():
    from render_entry import activate
    activate()
    a=arguments().parse_args()
    try: execute(a)
    except Exception as exc:
        try:
            import torch
            is_oom=isinstance(exc,torch.cuda.OutOfMemoryError)
        except ImportError: is_oom=False
        if is_oom and not a.formal_val and hasattr(a,'_run_uuid'):
            a.out.mkdir(parents=True,exist_ok=True)
            write_json_new(a.out/'metadata.json',{'exit_status':'oom','batch_size':a.batch_size,'run_uuid':a._run_uuid,'started_utc':a._started_utc,'finished_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'error':str(exc)})
        raise
if __name__=='__main__': main()
