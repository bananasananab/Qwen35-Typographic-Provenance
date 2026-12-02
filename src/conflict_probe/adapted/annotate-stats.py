import json
from pathlib import Path
P=Path('runs/conflict-probe-v01/producer')
for p in sorted(P.glob('*-stats.json')):
 d=json.loads(p.read_text(encoding='utf8'))
 for result in d['summary'].values():result['ci_level']=.95
 p.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
print('annotated per-seed descriptive confidence levels: 95%')
