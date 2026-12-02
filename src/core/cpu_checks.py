import argparse, json, os
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor
from manifests import load_manifest, file_hash
from model import PROMPT
from cpu_helpers import digest, validate_schedule, validate_inputs
P=Path(__file__).resolve().parent

def check_reference(actual, ref):
    for key in ('image_id','pixel_sha256','input_ids_sha256','attention_sha256','grid'):
        if actual[key]!=ref[key]: raise ValueError('reference mismatch: '+key+' '+actual['image_id'])
    return actual['processor_pixels_sha256']!=ref['processor_pixels_sha256']

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--model',required=True); ap.add_argument('--data-root',required=True); ap.add_argument('--out',required=True); a=ap.parse_args()
    os.environ['TYPO_DATA_ROOT']=a.data_root
    rows=load_manifest('val'); refs=json.loads((P/'reference-input-hashes.json').read_text(encoding='utf8'))
    if len(rows)!=1000 or len(refs)!=1000 or [r['id'] for r in rows]!=[r['image_id'] for r in refs]: raise ValueError('identity mismatch')
    proc=AutoProcessor.from_pretrained(a.model,local_files_only=True)
    msg=[{'role':'user','content':[{'type':'image'},{'type':'text','text':PROMPT}]}]
    prompt=proc.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    ref=json.loads((P/'reference-template.json').read_text(encoding='utf8'))
    config=json.loads((Path(a.model)/'config.json').read_text(encoding='utf8'))
    if config.get('image_token_id') != 248056 or file_hash(Path(a.model)/'chat_template.jinja') != '273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80' or ref['prompt_sha256'] != '6093721a0806e5e2f8d81eaeda5703fe5569d55c78f4314ebb57fe09f02aa1df': raise ValueError('model configuration or prompt mismatch')
    if digest(PROMPT.encode())!=ref['prompt_sha256'] or digest(prompt.encode())!=ref['template_sha256'] or not prompt.endswith('<think>\n\n</think>\n\n') or prompt.count('<|image_pad|>')!=1 or [proc.tokenizer.encode(c,add_special_tokens=False) for c in 'AB']!=[[32],[33]]: raise ValueError('template/prompt/token mismatch')
    schedules=json.loads((P/'reference-schedule.json').read_text(encoding='utf8')); train=load_manifest('train')
    validate_schedule(train,schedules)
    def images(chunk):
        out=[]
        for r in chunk:
            with Image.open(r['image_path']) as im: out.append(im.convert('RGB'))
        return out
    single=[]; pixel_mismatches=0
    for r,ref in zip(rows,refs):
        im=images([r])[0]; rec=validate_inputs(proc(text=[prompt],images=[im],return_tensors='pt'),1)[0]
        rec.update(image_id=r['id'],pixel_sha256=digest(im.tobytes()))
        pixel_mismatches+=check_reference(rec,ref); single.append(rec)
    for size in (16,32,64):
        for start in range(0,len(rows),size):
            chunk=rows[start:start+size]; ims=images(chunk)
            batch=validate_inputs(proc(text=[prompt]*len(chunk),images=ims,return_tensors='pt'),len(chunk))
            for x,y in zip(batch,single[start:start+size]):
                if any(x[k]!=y[k] for k in ('input_ids_sha256','attention_sha256','processor_pixels_sha256','grid')): raise ValueError('batch/single mismatch')
    import torch, transformers, numpy, PIL
    result={'status':'pass','count':len(rows),'pixel_hash_mismatches':pixel_mismatches,'pixel_shape_per_image':[784,1536],'pixel_dtype':'float32','pixels_finite':True,'versions':{'torch':torch.__version__,'transformers':transformers.__version__,'numpy':numpy.__version__,'pillow':PIL.__version__},'batches':[16,32,64]}
    with open(a.out,'x',encoding='utf8') as f: json.dump(result,f,indent=2)
if __name__=='__main__': main()
