"""Run one auxiliary stage from explicit JSON configuration; wrap with stage.py."""
import argparse,json
from pathlib import Path
from aux_runtime import gate,subset,adapter_runtime,image_items
from score_helpers import load_json,sha
from render_views import TEST,eval_view,configure_fonts

def select(g,c):
 rows=g.rows
 if c['pipeline']=='P':
  sub=load_json(c['subsets']); key='P_val_400' if c['split']=='val' else 'P600'
  obj=sub[key]; ids=sum(obj.values(),[]) if isinstance(obj,dict) else obj
  rows=subset(rows,ids,400 if c['split']=='val' else 600)
 return rows

def run(c):
 from aux_common import score_items,calibrate,replay
 kind=c['action'];pipe=c.get('pipeline');split=c.get('split')
 if kind=='calibrate':return calibrate(c['scores'],pipe,c['seed'],c['replay'],c['out'])
 if kind=='replay':return replay(c['scores'],c['observed'],pipe,c['seed'],c['out'])
 if pipe not in ('A0','P','E','E0') or split not in ('val','test'):raise ValueError('Invalid pipeline or split')
 seed=c['seed']
 if (pipe=='A0' and seed!=0) or (pipe=='P' and seed!=20261111) or (pipe in ('E','E0') and seed not in (20261111,20261112,20261113)):raise ValueError('Invalid seed')
 g=gate(split,c['data_root'],c.get('lock'),c.get('registered_sha'));rows=select(g,c)
 threshold=None
 if split=='test':
  entry=g.lock['a0'] if pipe=='A0' else g.lock['pipelines'][pipe]
  if entry['status']!='locked':raise PermissionError('Pipeline not locked')
  threshold=float(next(x['tau'] for x in entry['calibrations'] if x['seed']==seed))
  if pipe!='A0':
   model=next(x for x in g.lock['models'] if x['arm']=='C' and x['seed']==seed)
   if sha(c['weights'])!=model['weights']['sha256']:raise PermissionError('Weight mismatch')
  if pipe=='P' and sha(c['subsets'])!=g.lock['subsets']['sha256']:raise PermissionError('Subset mismatch')
 configure_fonts(c['fonts']);views=['clean'] if split=='val' or pipe=='A0' else TEST
 if kind=='cache':
  if pipe not in ('E','E0'):raise ValueError('Invalid cache pipeline')
  from erase_cache import build,make_eraser
  eraser=make_eraser(c['ocr_dir'],c['lama_dir'],c['lama_source'],c.get('use_lama',True))
  return build(g,rows,views,eval_view,eraser,c['out'])
 if kind not in ('score','score-replay'):raise ValueError('Unknown action')
 total=len(rows)*len(views)
 indices=None
 if kind=='score-replay':
  indices=set(range(min(2,total))) if pipe=='P' else set(range(min(16,total))) | set(range(max(16,total-((total%16) or 16)),total))
 workers=c.get('workers',1)
 if workers not in (1,4,8):raise ValueError('workers must be 1, 4, or 8')
 records=None;cache=None
 if pipe in ('E','E0'):
  from score_erase import cache_records,check_replay_files
  cache=c['cache']
  if sha(Path(cache)/'manifest.json')!=c['cache_sha256']:raise ValueError('Cache manifest hash mismatch')
  records=cache_records(rows,views,cache)
  if indices is not None:check_replay_files(g,rows,records,cache,pipe,workers)
 if indices is not None and cache is None:
  from score_erase import check_sources
  check_sources(g,rows,workers)
 if workers==1 and cache is None and indices is None:
  items=image_items(g,rows,views)
 else:
  from parallel_items import ordered
  items=ordered(g,rows,views,c['fonts'],workers,cache,pipe,records,indices)
 expected=len(indices) if kind=='score-replay' else len(rows)*len(views)
 if pipe=='A0':
  from score_a0 import load_original,run as score
  count=score(items,load_original(c['model']),split,c['out'],threshold)
 else:
  model,processor,prompt=adapter_runtime(c['model'],c['weights'],seed,c['train_receipt'])
  if pipe=='P':
   from score_p import run as score
   count=score(items,model,processor,split,c['out'],threshold)
  else:
   from score_core import score_batch
   count=score_items(items,lambda images:score_batch(model,processor,prompt,images),pipe,seed,split,c['out'],threshold=threshold)
 if count!=expected:raise ValueError('Incomplete auxiliary score output')
 return count

def main():
 from render_entry import activate
 activate()
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(load_json(a.config))
if __name__=='__main__':main()
