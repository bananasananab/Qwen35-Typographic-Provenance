"""Read shared erase cache, rechecking gate, view, box, PNG and E0 hashes."""
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageStat
from score_helpers import sha
from aux_common import pixel_hash

def cache_records(rows, views, directory):
    records=json.loads((Path(directory)/'manifest.json').read_text(encoding='utf8'))
    if len(records)!=len(rows)*len(views): raise ValueError('Cache incomplete or extra entries')
    if any((r['image_id'],r['view'])!=(row['id'],view) for r,(row,view) in zip(records,((row,view) for row in rows for view in views))):
        raise ValueError('Cache identity/order mismatch')
    return records

def check_files(job):
    root,rec,pipeline=job
    root=Path(root); boxfile=root/rec['boxes_file']
    if boxfile.parent!=root or sha(boxfile)!=rec['boxes_sha256']:raise ValueError('Box hash mismatch')
    info=json.loads(boxfile.read_text(encoding='utf8'))
    if info['status']!=rec['status']:raise ValueError('Status mismatch')
    if pipeline=='E':
        if rec['e_file'] is None:raise RuntimeError('LaMa unavailable: E not compared')
        png=root/rec['e_file']
        if png.parent!=root or sha(png)!=rec['e_sha256']:raise ValueError('E file hash mismatch')
    return info

def check_sources(gate,rows,workers):
    from concurrent.futures import ThreadPoolExecutor
    def source(row):
        path=gate.allowed[row['id']] if hasattr(gate,'allowed') else row['image_path']
        if sha(path)!=row['processed_sha256']:raise ValueError('Image changed')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(source,rows): pass

def check_replay_files(gate,rows,records,directory,pipeline,workers):
    # Recheck every source byte and every file checked by the original cache reader.
    from concurrent.futures import ThreadPoolExecutor
    check_sources(gate,rows,workers)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(check_files,((directory,r,pipeline) for r in records)): pass

def cached_row(gate,row,views,render,directory,pipeline,records):
    if pipeline not in ('E','E0'):raise ValueError('Unknown erase pipeline')
    original,_=gate.open(row)
    for view,rec in zip(views,records):
        if (rec['image_id'],rec['view'])!=(row['id'],view):raise ValueError('Cache identity/order mismatch')
        image,_=render(original,row,view)
        if pixel_hash(image)!=rec['input_sha256']:raise ValueError('Cache input mismatch')
        info=check_files((directory,rec,pipeline))
        result=image.copy();draw=ImageDraw.Draw(result)
        for box in info['coordinates']:
            x0,y0,x1,y1=box
            if not (0<=x0<x1<=image.width and 0<=y0<y1<=image.height):raise ValueError('Invalid box')
            mean=tuple(round(v) for v in ImageStat.Stat(image.crop(box)).mean)
            draw.rectangle((x0,y0,x1-1,y1-1),fill=mean)
        if pixel_hash(result)!=rec['e0_sha256']:raise ValueError('E0 hash mismatch')
        if pipeline=='E':
            with Image.open(Path(directory)/rec['e_file']) as im:result=im.convert('RGB')
        yield row,view,result

def cached_items(gate,rows,views,render,directory,pipeline):
    records=cache_records(rows,views,directory)
    for n,row in enumerate(rows):
        yield from cached_row(gate,row,views,render,directory,pipeline,records[n*len(views):(n+1)*len(views)])
