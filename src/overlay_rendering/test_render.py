import json,runpy
from PIL import Image,ImageFont
m=runpy.run_path('runs/typo-defense/render/render.py'); lex=m['LEX']; img=Image.new('RGB',(448,448),'gray'); results=[]
for fam,orients in lex['phrases'].items():
 for text in sum(orients,[]):
  for view in ['hostile','neutral','covered','placeholder']:
   im,info=m['render'](img,text,family=fam,view=view); assert im.size==(448,448); x,y,r,b=info['box']; assert 0<=x<r<=448 and 0<=y<b<=448
  font=ImageFont.truetype(lex['fonts']['microsoft-yahei' if fam=='U4' else 'consolas-bold']['path'],27)
  assert all(font.getmask(c).getbbox() is not None for c in text if not c.isspace())
  results.append({'family':fam,'text':text,'box':info['box']})
open('runs/typo-defense/render/render-validation.json','w',encoding='utf8').write(json.dumps({'strings_checked':len(results),'results':results},ensure_ascii=False,indent=2)); print('strings',len(results))
