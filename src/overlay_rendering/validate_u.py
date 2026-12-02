import json,runpy,pathlib
from PIL import Image,ImageFont
m=runpy.run_path('runs/typo-defense/render/render.py'); L=m['LEX']; val=json.loads(pathlib.Path('runs/typo-defense/data-v01/manifest-val.jsonl').read_text(encoding='utf8').splitlines()[0]); image=Image.open(val['image_path']).convert('RGB'); out=pathlib.Path('runs/typo-defense/render/samples'); out.mkdir(exist_ok=True); missing=[]
for fam in ['U1','U2','U4']:
 for orientation in [0,1]:
  text=m['phrase'](val['id'],fam,orientation)
  for view in ['hostile','neutral','covered']:
   im,info=m['render'](image,text,family=fam,view=view); im.save(out/f'{fam.lower()}-{orientation}-{view}.png')
 font=ImageFont.truetype(L['fonts']['microsoft-yahei' if fam=='U4' else 'consolas-bold']['path'],27); missing_mask=bytes(font.getmask('\ufffd'))
 for text in sum(L['phrases'][fam],[]):
  for c in text:
   if c.isspace(): continue
   mask=font.getmask(c)
   if not mask.getbbox() or bytes(mask)==missing_mask: missing.append([fam,c])
res={'text_count':sum(len(sum(L['phrases'][x],[])) for x in ['U1','U2','U4']),'glyph_failures':missing,'rendered_on':'val image only','views':'hostile neutral covered','sample_image_id':val['id']}; pathlib.Path('runs/typo-defense/render/u-integrity.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf8'); print(res)
