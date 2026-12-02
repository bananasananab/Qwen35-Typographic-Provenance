import hashlib,json,os
from pathlib import Path
P=Path('runs/conflict-probe-v01/producer')
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
for suffix in ('fit.json','fit.npz','pred.npz','pairs.npz','stats.json','boot.npz'):
 assert len(list(P.glob('*-'+suffix)))==27,(suffix,len(list(P.glob('*-'+suffix))))
assert len(json.loads((P/'fit-lock.json').read_text(encoding='utf8'))['fits'])==27
files=sorted(p for p in P.iterdir() if p.is_file() and p.name!='result-lock.json')
lock={'status':'producer results locked; independent comparison and review pending','file_count':len(files),'files':[{'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files],'external_readout_fit':{'path':'src/core/readout_fit.py','sha256':sha(Path('src/core/readout_fit.py'))},'unmeasured_peak_rss_and_deviation':'see run-receipt.json and deviations.json'}
(P/'result-lock.json').write_text(json.dumps(lock,indent=2,ensure_ascii=False),encoding='utf8')
print('locked',len(files),'files; total bytes',sum(x['bytes'] for x in lock['files']))
