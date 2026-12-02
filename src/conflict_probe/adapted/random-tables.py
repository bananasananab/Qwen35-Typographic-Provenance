import json,hashlib,numpy as np
from pathlib import Path
P=Path('runs/conflict-probe-v01/producer')
rows=[json.loads(s) for s in open('runs/answer-readout-v01/cloud-run/rows.jsonl',encoding='utf8')]
val=sorted({r['source_group_id'] for r in rows if r['split']=='val'}); test=[r for r in rows if r['split']=='test' and r['generator'] in ('real','stable_diffusion_v_1_4')]; groups=[sorted({r['source_group_id'] for r in test if r['label']==i}) for i in (0,1)]
assert list(map(len,groups))==[1000,500] and len(val)==1000
gen=np.random.Generator(np.random.PCG64(20261116)); flips=np.array([gen.integers(0,2,size=1000,dtype=np.int64,endpoint=False) for _ in range(20)],dtype=np.uint8)
gen=np.random.Generator(np.random.PCG64(20261116)); boots=np.empty((10000,1500),dtype=np.uint16)
for i in range(10000):
 boots[i,:1000]=np.bincount(gen.integers(0,1000,size=1000,dtype=np.int64,endpoint=False),minlength=1000)
 boots[i,1000:]=np.bincount(gen.integers(0,500,size=500,dtype=np.int64,endpoint=False),minlength=500)
np.savez_compressed(P/'random-tables.npz',flips=flips,bootstrap=boots)
(P/'identities.json').write_text(json.dumps({'val':val,'test':groups},ensure_ascii=False),encoding='utf8')
(P/'random-tables.json').write_text(json.dumps({'flips_sha256':hashlib.sha256(flips.tobytes()).hexdigest(),'bootstrap_sha256':hashlib.sha256(boots.astype('<u2').tobytes()).hexdigest(),'identities_sha256':hashlib.sha256((P/'identities.json').read_bytes()).hexdigest(),'rng':'independent PCG64(20261116), sorted ids, real then SD per draw'},indent=2),encoding='utf8')
(P/'test-rows.json').write_text(json.dumps(test,ensure_ascii=False,separators=(',',':')),encoding='utf8')
print('generated 20 flips and 10000 stratified bootstrap group multiplicities')
