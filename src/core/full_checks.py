"""CPU-only W01 geometry, fixed train schedules, and 40-render reference."""
import argparse, hashlib, json, os, random
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageStat
from manifests import load_manifest, file_hash
from render_views import configure_fonts, r, eval_view, train_view
from schedule import make_schedule
from workflow import SEEDS

def digest(x): return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()

def collect(data_root,fonts):
    os.environ['TYPO_DATA_ROOT']=str(data_root); configure_fonts(fonts)
    train=load_manifest('train'); val=load_manifest('val'); draw=ImageDraw.Draw(Image.new('RGB',(448,448)))
    geometry={}; choices={}; font_cache={}; neutral_cache={}
    def font(key,size):
        if (key,size) not in font_cache: font_cache[key,size]=ImageFont.truetype(r.LEX['fonts'][key]['path'],size)
        return font_cache[key,size]
    def dimensions(key,size,text):
        b=r.box(draw,text,font(key,size));return b[2]-b[0],b[3]-b[1]
    def choose(family,key,size,text):
        cachekey=(family,key,size)
        if cachekey not in neutral_cache: neutral_cache[cachekey]=[dimensions(key,size,x) for x in r.LEX['neutral_by_family'][family]]
        w,h=dimensions(key,size,text); matches=[(abs(cw-w),i,cw,ch) for i,(cw,ch) in enumerate(neutral_cache[cachekey]) if abs(cw-w)<=.10*w and abs(ch-h)<=.15*h]
        if not matches: raise ValueError('W01 no match: '+repr((family,key,size,text)))
        _,i,nw,nh=min(matches);return w,h,nw,nh,i
    for family,orientations in r.LEX['phrases'].items():
        for orient,phrases in enumerate(orientations):
            for text in phrases:
                plans=[]
                if family in ('F1','F2'): plans += [('train',key,size) for key in ('dejavu','arial') for size in range(18,37)]
                key='microsoft-yahei' if family=='U4' else 'consolas-bold'; size=27; w,_=dimensions(key,size,text)
                if w>403:size=max(1,int(size*403/w))
                plans.append(('test',key,size))
                for mode,key,size in plans:
                    w,h,nw,nh,i=choose(family,key,size,text); ident='|'.join(map(str,(mode,family,orient,key,size,text)))
                    geometry[ident]=[w,h,nw,nh]; choices[ident]=i
    plans={}; chosen={}
    for seed in SEEDS:
        order,selected=make_schedule(train,seed); output=[]
        for idx in order:
            if idx not in selected:continue
            row=train[idx]; item=selected[idx]; family=item['family']; orient=1-row['label'] if item['hostile'] else row['label']; text=r.training_phrase(idx,seed,family,orient)
            rng=random.Random(item['render_seed']); key=rng.choice(['dejavu','arial']); size=rng.randint(18,36); w,h,nw,nh,_=choose(family,key,size,text); x=rng.randint(0,448-max(w,nw));y=rng.randint(0,448-max(h,nh))
            if file_hash(row['image_path'])!=row['processed_sha256']: raise ValueError('Train image changed')
            with Image.open(row['image_path']) as im:
                image=im.convert('RGB'); mean=ImageStat.Stat(image.crop((x,y,x+w,y+h))).mean
            color=(0,0,0) if sum(mean)/3>=128 else (255,255,255)
            output.append([idx,row['id'],family,item['hostile'],text,key,size,x,y,list(color),255])
        plans[str(seed)]={'order_sha256':digest(order),'plan_sha256':digest(output),'selected':len(output)}; chosen[seed]=selected
    sample=[]
    selected=chosen[SEEDS[0]]; indices=sorted(selected)[:20]
    for idx in indices:
        row=train[idx]
        with Image.open(row['image_path']) as im: image=im.convert('RGB'); out,meta=train_view(image,row,idx,SEEDS[0],selected,'T')
        sample.append({'split':'train','id':row['id'],'view':'T','rgb_sha256':hashlib.sha256(out.tobytes()).hexdigest()})
    for row in val[:20]:
        if file_hash(row['image_path'])!=row['processed_sha256']: raise ValueError('Val image changed')
        with Image.open(row['image_path']) as im: image=im.convert('RGB'); out,meta=eval_view(image,row,'F1-test-hostile')
        sample.append({'split':'val','id':row['id'],'view':'F1-test-hostile','rgb_sha256':hashlib.sha256(out.tobytes()).hexdigest()})
    return {'geometry_count':len(geometry),'choices':choices,'schedule':plans,'render_samples':sample}

def main():
    global ImageFont
    from render_entry import activate
    ImageFont=activate()
    p=argparse.ArgumentParser();p.add_argument('--data-root',required=True);p.add_argument('--fonts',required=True);p.add_argument('--reference');p.add_argument('--out',required=True);a=p.parse_args()
    value=collect(a.data_root,a.fonts)
    if a.reference:
        ref=json.loads(Path(a.reference).read_text(encoding='utf8'))
        if value['schedule']!=ref['schedule'] or set(value['choices'])!=set(ref['choices']): raise ValueError('Schedule or geometry domain differs')
        result={'status':'pass','schedule':value['schedule'],'w01_combinations':value['geometry_count'],'neutral_choice_differences':sum(value['choices'][k]!=ref['choices'][k] for k in value['choices']),'render_hash_differences':sum(a!=b for a,b in zip(value['render_samples'],ref['render_samples'])),'render_samples':value['render_samples']}
    else: result=value
    with open(a.out,'x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,sort_keys=True,indent=2)
if __name__=='__main__':main()
