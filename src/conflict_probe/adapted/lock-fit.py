import json,hashlib,time
from pathlib import Path
P=Path('runs/conflict-probe-v01/producer')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1048576),b''): h.update(b)
 return h.hexdigest()
inputs=['outputs/conflict-probe-plan-v01.md','outputs/conflict-probe-design-freeze-v01.json','runs/conflict-probe-v01/cache-inventory-v01.json','runs/conflict-probe-v01/input-verification-v01.json','runs/conflict-probe-v01/execution-clarification-v01.md','runs/conflict-probe-v01/execution-clarification-v01.json']
expected=['e3d7b5d08476626d9f0535cdec46ee007f27c01a9ad8e31dde871908477d384e','36a3fd00d2a5443d5f942fcdd137921c6005780cc6f3754d8963c916e8a90914',None,None,'218b512504740184ec3fa209b510dca71067ebadfba46f9c6b583a0f91cff442',None]
assert all(v is None or sha(p)==v for p,v in zip(inputs,expected))
files=sorted(P.glob('*-fit.json')); assert len(files)==27
for f in files:
 d=json.loads(f.read_text(encoding='utf8')); assert len(d['outcomes'])==4; assert sha(d['parameter_file'])==d['parameter_sha256']
lock={'created_unix':time.time(),'input':{p:sha(p) for p in inputs},'fits':{str(p):sha(p) for p in files},'parameter_files':{json.loads(f.read_text(encoding='utf8'))['parameter_file']:json.loads(f.read_text(encoding='utf8'))['parameter_sha256'] for f in files},'source_code':sha(P/'fit.py'),'scope':'all 108 val-trained probes locked before test feature access'}
(P/'fit-lock.json').write_text(json.dumps(lock,indent=2),encoding='utf8')
print('locked',len(files),'model-layer files, 108 probes')
