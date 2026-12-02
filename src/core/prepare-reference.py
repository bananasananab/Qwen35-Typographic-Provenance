import csv, json, os, argparse
from pathlib import Path
from cpu_helpers import digest, schedule_hash
from manifests import load_manifest
from model import PROMPT
from transformers import AutoProcessor
p=Path(__file__).resolve().parent
ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--data-root',required=True); ap.add_argument('--csv',required=True); a=ap.parse_args()
os.environ['TYPO_DATA_ROOT']=a.data_root
rows=load_manifest('val')
with open(a.csv,encoding='utf8',newline='') as f: records=list(csv.DictReader(f))
if len(records)!=1000 or [r['image_id'] for r in records]!=[r['id'] for r in rows] or any(r['view']!='clean' for r in records): raise ValueError('reference identity/order')
keys=('image_id','pixel_sha256','input_ids_sha256','attention_sha256','processor_pixels_sha256','grid')
out=[]
for r in records:
 d={k:r[k] for k in keys}; d['grid']=json.loads(d['grid']); out.append(d)
(p/'reference-input-hashes.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
processor=AutoProcessor.from_pretrained(a.model,local_files_only=True)
msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':PROMPT}]}]
t=processor.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
(p/'reference-template.json').write_text(json.dumps({'prompt_sha256':digest(PROMPT.encode()),'template_sha256':digest(t.encode())},indent=2)+'\n',encoding='utf8')
train=load_manifest('train')
(p/'reference-schedule.json').write_text(json.dumps({str(s):schedule_hash(train,s) for s in (20261111,20261112,20261113)},indent=2)+'\n',encoding='utf8')
