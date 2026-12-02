"""Artificial locks exercise metadata assembly only; no real natural result read."""
import hashlib,json,pathlib,subprocess,sys,tempfile
here=pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=here) as d:
    d=pathlib.Path(d);natural=d/'natural-lock.json';natural.write_text(json.dumps({'status':'pass','valid_count':12000,'image_forwards_attempted':12000,'forward_attempts':3000,'preexecution_lock_sha256':'a'*64,'files':[{'path':'main-natural-bits.npy','bytes':147456128,'sha256':'b'*64,'dtype':'<u2','shape':[10,600,2,3,2048]}]}))
    nh=hashlib.sha256(natural.read_bytes()).hexdigest();ind=d/'independent-lock.json';ind.write_text(json.dumps({'status':'pass','natural_lock_sha256':nh,'preexecution_lock_sha256':'a'*64}))
    out=d/'metadata';cmd=[sys.executable,str(here/'assemble-deployment.py'),'--natural-lock',str(natural),'--natural-independent-lock',str(ind),'--cloud-natural-lock','/synthetic/natural/main-natural-lock.json','--cloud-independent-lock','/synthetic/independent/lock.json','--output-dir',str(out)]
    p=subprocess.run(cmd,capture_output=True,text=True);assert p.returncode==0,p.stderr
    manifest=json.loads((out/'implementation-manifest-v01.json').read_text());base=json.loads((out/'base-release-draft-v01.json').read_text());pair=json.loads((out/'pair-release-draft-v01.json').read_text());supb=json.loads((out/'supervisor-base128-draft-v01.json').read_text());supp=json.loads((out/'supervisor-finalpair-draft-v01.json').read_text())
    assert manifest['code_files']==base['code_files']==pair['code_files'] and manifest['input_files']==base['input_files']==pair['input_files']
    assert len(manifest['code_files'])==6 and len(manifest['input_files'])==512
    assert all(x['status']=='draft_not_approved' for x in (base,pair,supb,supp))
    assert base['natural_lock_sha256']==nh and pair['base_lock_sha256'] is None
    assert supb['stage_cap_seconds']==supp['stage_cap_seconds']==5400 and supb['prior_stage_seconds'] is None
    assert supb['command'][3]=='base128' and supp['command'][3]=='finalpair'
    ind.write_text(json.dumps({'status':'pass','natural_lock_sha256':nh,'preexecution_lock_sha256':'wrong'}));p2=subprocess.run(cmd[:-1]+[str(d/'bad')],capture_output=True,text=True);assert p2.returncode!=0 and not (d/'bad').exists()
    print(json.dumps({'status':'pass','code_files':6,'input_files':512,'two_phases':'unsigned','mismatch_rejected':True,'scientific_data_used':False}))
