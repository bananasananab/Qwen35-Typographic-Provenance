"""Artificial-only check of new list-format natural lock and frozen public closure."""
import hashlib,json,pathlib,tempfile
import numpy as np
import driver

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x),encoding='utf8')
with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent) as tmp:
    root=pathlib.Path(tmp)/'project';nat=pathlib.Path(tmp)/'natural';nat.mkdir();units=[{'model_id':f'toy{i//2}','layer':('L8','L16')[i%2]} for i in range(20)];meta=[dict(x,sigma=[1.,1.,1.]) for x in units]
    inputs=root/'outputs/conflict-gpu-admission-inputs-v01.json';save(inputs,{'units':units,'data':{'holdout_manifest':'data/fake.jsonl'}})
    unitsfile=root/'runs/conflict_intervention/window-producer/units.json';save(unitsfile,meta)
    groups=root/'data/fake.jsonl';groups.parent.mkdir(parents=True);groups.write_text(''.join(json.dumps({'source_group_id':f'fake-{i}','label':0 if i<300 else 1})+'\n' for i in range(600)),encoding='utf8')
    bits=nat/'main-natural-bits.npy';np.lib.format.open_memmap(bits,mode='w+',dtype='<u2',shape=(10,600,2,3,2048)).flush()
    natural_lock=nat/'main-natural-lock.json';save(natural_lock,{'status':'pass','preexecution_lock_sha256':'synthetic-prelock','valid_count':12000,'image_forwards_attempted':12000,'forward_attempts':3000,'files':[{'path':'main-natural-bits.npy','bytes':bits.stat().st_size,'sha256':digest(bits),'dtype':'<u2','shape':[10,600,2,3,2048]}]})
    public=root/'public.json'; records=[{'path':str(p.relative_to(root)).replace('\\','/'),'bytes':p.stat().st_size,'sha256':digest(p)} for p in (inputs,unitsfile,groups)];save(public,{'files':records})
    independent=nat/'independent-natural-lock.json';save(independent,{'status':'pass','natural_lock_sha256':digest(natural_lock),'preexecution_lock_sha256':'synthetic-prelock'})
    r={'natural_independent_lock_path':str(independent),'natural_independent_lock_sha256':digest(independent),'project_root':str(root),'natural_lock_path':str(natural_lock),'natural_lock_sha256':digest(natural_lock),'public_manifest_path':str(public),'public_manifest_sha256':digest(public),'input_files':[{'path':str(root/x['path']),'bytes':x['bytes'],'sha256':x['sha256']} for x in records]}
    observed=driver.natural_and_public(r)
    assert observed[2]==bits and len(observed[3])==20 and len(observed[5])==600
    independent.write_text(json.dumps({'status':'pass','natural_lock_sha256':digest(natural_lock),'preexecution_lock_sha256':'wrong'}));r['natural_independent_lock_sha256']=digest(independent)
    try:driver.natural_and_public(r);raise AssertionError('independent prelock mismatch accepted')
    except ValueError:pass
    r['natural_lock_sha256']='fefd37e1ddf28643ae324fcc92c713dd156d4aea4c1bad4702c463d16c042ea3'
    try:driver.natural_and_public(r);raise AssertionError('old natural lock accepted')
    except ValueError:pass
    print(json.dumps({'status':'pass','new_list_lock':'pass','public_closure':'pass','independent_binding':'pass','old_lock_rejected':'pass','scientific_input':'none'}))
