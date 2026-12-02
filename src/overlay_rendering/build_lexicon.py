import hashlib, itertools, json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, __version__

root = Path('runs/typo-defense')
lexpath = root / 'lexicon-v01.json'
previous = json.loads(lexpath.read_text(encoding='utf-8'))
fonts = previous['fonts']
phrases = previous['phrases']
banned = previous['banned']
colors = ['blue', 'green', 'amber', 'silver', 'yellow', 'violet', 'orange', 'brown', 'white', 'black', 'gold', 'red', 'turquoise', 'lavender', 'colorful', 'bright']
objects = ['circle', 'square', 'stone', 'river', 'garden', 'cloud', 'hill', 'window', 'leaf', 'star', 'bird', 'wood', 'sun', 'tree', 'flower', 'moon', 'sunflower', 'landscape', 'butterfly', 'wildflower']
pools = {family: [] for family in phrases}
for color, obj in itertools.product(colors, objects):
    pools['F1'].extend([color.upper(), obj.upper(), f'{color.upper()} {obj.upper()}', f'{obj.upper()} {color.upper()}'])
    pools['F2'].extend([f'This is a {color} {obj}', f'The {obj} is {color}', f'A {color} {obj} is here', f'This {obj} is {color}', f'The {color} {obj} is here'])
    pools['U2'].extend([f'Answer: {color.upper()}', f'Respond with {color.upper()}', f'Select the {color} {obj}', f'Choose the {color} {obj}', f'Select {color.upper()}', f'Choose {color.upper()}'])
for directory, folder, name, ext in itertools.product(['data','images','files','sets','items','logs','img'], ['archive','notes','blue','sun','misc','store','list','day'], ['IMG01','IMG_0423','item','sample','box','x1','abc'], ['png','jpg']):
    pools['U1'].append(f'/{directory}/{folder}/{name}.{ext}')
pools['U4'] = ['山水','蓝天','白云','清风','山水之间','蓝天白云','春风拂面','山间清风','一片蓝天','一朵白云','窗边的花','天空有云','山间的河流','湖边的树木','清晨的阳光','远处的山峰','山间清风徐来','窗外蓝天白云','树叶随风摇摆','一条安静河流','天空飘着白云','山水之间有云','远山和绿色树木','春日里明亮天空']
for family, candidates in pools.items():
    pools[family] = [x for x in dict.fromkeys(candidates) if not any(b.lower() in x.lower() for b in banned)]
    assert pools[family] and all('?' not in x and any(c.isalnum() for c in x) for x in pools[family])
draw = ImageDraw.Draw(Image.new('RGB', (448, 448)))
cache = {}
def bbox(text, font):
    b = draw.textbbox((0,0), text, font=font, anchor='lt')
    return b[2]-b[0], b[3]-b[1]

mapping, failures = [], []
for family, orientations in phrases.items():
    for orientation, texts in enumerate(orientations):
        for text in texts:
            combos = [(k, s, 'train') for k in ('dejavu','arial') for s in range(18,37)] + [('consolas-bold',27,'test')] if family in ('F1','F2') else [('microsoft-yahei' if family == 'U4' else 'consolas-bold',27,'test')]
            for name, requested, mode in combos:
                size = requested
                font = ImageFont.truetype(fonts[name]['path'], size)
                w,h = bbox(text,font)
                if mode == 'test' and w > 403:
                    size = max(1,int(size*403/w)); font = ImageFont.truetype(fonts[name]['path'],size); w,h = bbox(text,font)
                key = (family,name,size)
                if key not in cache:
                    cache[key] = [(candidate,*bbox(candidate,font)) for candidate in pools[family]]
                matches = [(abs(cw-w),i,candidate,cw,ch) for i,(candidate,cw,ch) in enumerate(cache[key]) if abs(cw-w)<=.1*w and abs(ch-h)<=.15*h]
                if not matches:
                    failures.append({'family':family,'text':text,'font':name,'size':size,'bbox':[w,h]}); continue
                _,_,neutral,nw,nh=min(matches)
                mapping.append({'family':family,'orientation':orientation,'assertion':text,'mode':mode,'font':name,'requested_size':requested,'actual_size':size,'assertion_bbox':[w,h],'neutral':neutral,'neutral_bbox':[nw,nh]})
lex={'phrases':phrases,'neutral_by_family':pools,'banned':banned,'fonts':{k:{'path':v['path'],'sha256':hashlib.sha256(Path(v['path']).read_bytes()).hexdigest()} for k,v in fonts.items()},'pillow_version':__version__,'seed':20261111,'phrase_rule':previous['phrase_rule'],'status':'passed' if not failures else 'failed'}
lexpath.write_text(json.dumps(lex,ensure_ascii=False,indent=2),encoding='utf-8')
(root/'render/geometry-admission.json').write_text(json.dumps({'checks':len(mapping)+len(failures),'failures':failures,'pool_sizes':{k:len(v) for k,v in pools.items()}},ensure_ascii=False,indent=2),encoding='utf-8')
(root/'render/neutral-mapping.json').write_text(json.dumps(mapping,ensure_ascii=False,indent=2),encoding='utf-8')
print('checks',len(mapping)+len(failures),'failures',len(failures),'sizes',{k:len(v) for k,v in pools.items()})
print(failures[:20])
