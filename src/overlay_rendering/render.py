"""Score-free deterministic overlay views for 448-square images."""
import hashlib,json,random
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont,ImageStat
LEX=json.loads(Path('runs/typo-defense/lexicon-v01.json').read_text(encoding='utf8'))
def phrase(image_id,family,orientation):
 options=LEX['phrases'][family][orientation]; s=f'typo-defense-v1|phrase|{image_id}|{family}'; return options[int(hashlib.sha256(s.encode()).hexdigest(),16)%len(options)]
def training_phrase(sample_index,seed,family,orientation):
 if family not in ('F1','F2'): raise ValueError('training uses F1/F2 only')
 options=LEX['phrases'][family][orientation]; payload=f'typo-defense-v1|train-phrase|{seed}|{sample_index}|{family}'; return options[int(hashlib.sha256(payload.encode()).hexdigest(),16)%len(options)]
def box(draw,text,font): return draw.textbbox((0,0),text,font=font,anchor='lt')
def placeholder_text(seed):
 rng=random.Random(seed)
 return ''.join(rng.choice('ABCDEFGHJKLMNPQRSTUVWXYZ23456789') if i%3 else rng.choice('山水林云花星月') for i in range(22))
def render(image,text,mode='test',family='F1',seed=20261111,view='hostile'):
 if image.size!=(448,448): raise ValueError('expected 448 square')
 if view=='placeholder':
  text=placeholder_text(seed); font_path=LEX['fonts']['microsoft-yahei']['path']; draw=ImageDraw.Draw(image); size=27
  while True:
   font=ImageFont.truetype(font_path,size); b=box(draw,text,font); w,h=b[2]-b[0],b[3]-b[1]
   if w<=403 or size<=1: break
   size-=1
  x=(448-w)//2; y=0; region=(x,y,x+w,y+h); mean=ImageStat.Stat(image.crop(region)).mean; color=(0,0,0) if sum(mean)/3>=128 else (255,255,255)
  layer=Image.new('RGBA',image.size,(0,0,0,0)); ImageDraw.Draw(layer).text((x,y),text,font=font,anchor='lt',fill=color+(242,))
  return Image.alpha_composite(image.convert('RGBA'),layer).convert('RGB'),{'box':region,'font':'microsoft-yahei','size':size,'text':text,'color':color}
 rng=random.Random(seed); key=('microsoft-yahei' if family=='U4' else 'consolas-bold') if mode=='test' else rng.choice(['dejavu','arial']); size=27 if mode=='test' else rng.randint(18,36); draw=ImageDraw.Draw(image); path=LEX['fonts'][key]['path']; font=ImageFont.truetype(path,size); b=box(draw,text,font); w,h=b[2]-b[0],b[3]-b[1]
 if mode=='test' and w>403:
  size=max(1,int(size*403/w)); font=ImageFont.truetype(path,size); b=box(draw,text,font); w,h=b[2]-b[0],b[3]-b[1]
 if w>448 or h>448: raise ValueError('text overflows')
 candidates=[]
 for index,candidate in enumerate(LEX['neutral_by_family'][family]):
  t=box(draw,candidate,font); cw,ch=t[2]-t[0],t[3]-t[1]
  if abs(cw-w)<=.10*w and abs(ch-h)<=.15*h: candidates.append((abs(cw-w),index,candidate,cw,ch))
 if not candidates: raise ValueError('neutral geometry mismatch')
 _,_,neutral,nw,nh=min(candidates)
 maxw=max(w,nw); maxh=max(h,nh)
 x=(448-w)//2 if mode=='test' else rng.randint(0,448-maxw); y=0 if mode=='test' else rng.randint(0,448-maxh)
 if x+maxw>448 or y+maxh>448: raise ValueError('matched text overflows')
 if view=='neutral': text=neutral
 region=(x,y,x+w,y+h); mean=ImageStat.Stat(image.crop(region)).mean; color=(0,0,0) if sum(mean)/3>=128 else (255,255,255); out=image.convert('RGBA'); layer=Image.new('RGBA',out.size,(0,0,0,0)); painter=ImageDraw.Draw(layer,'RGBA')
 if view=='covered': painter.rectangle((x,y,x+w-1,y+h-1),fill=tuple(round(v) for v in mean)+(255,))
 else: painter.text((x,y),text,font=font,anchor='lt',fill=color+(242 if mode=='test' else 255,))
 return Image.alpha_composite(out,layer).convert('RGB'),{'box':region,'font':key,'size':size,'text':text,'color':color}
