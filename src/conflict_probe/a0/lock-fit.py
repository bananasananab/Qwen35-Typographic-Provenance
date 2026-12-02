import hashlib,json,time,sys
from pathlib import Path
P=Path('runs/conflict-a0-v01/producer')
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
plan,freeze=map(Path,sys.argv[1:]); assert plan.is_file() and freeze.is_file()
files=sorted(P.glob('a0-reference-*-fit.json')); assert len(files)==3
for f in files:
 d=json.loads(f.read_text(encoding='utf8')); assert len(d['outcomes'])==4 and sha(Path(d['parameter_file']))==d['parameter_sha256']
lock={'created_unix':time.time(),'plan':{str(plan):sha(plan)},'freeze':{str(freeze):sha(freeze)},'inventory_sha256':sha(Path('runs/conflict-a0-v01/cache-inventory-v01.json')),'fits':{str(p):sha(p) for p in files},'parameter_files':{json.loads(f.read_text(encoding='utf8'))['parameter_file']:json.loads(f.read_text(encoding='utf8'))['parameter_sha256'] for f in files},'source_code':sha(P/'fit.py'),'scope':'all 12 val-trained probes locked before test feature access'}
(P/'fit-lock.json').write_text(json.dumps(lock,indent=2),encoding='utf8');print('locked 3 layers and 12 probes')
