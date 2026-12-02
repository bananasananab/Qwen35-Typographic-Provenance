"""Frozen causal holdout preparation. Public entry accepts only the pinned real sources."""
import argparse
import collections
import concurrent.futures
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
import pyarrow as pa
from PIL import Image

GEN = 'stable_diffusion_v_1_4'
REVISION = '3f4b9f921a673be09a93b335ed728cea0c6ecf33'
SHARDS = {
 'data-00000-of-00189.arrow': (500627328, '78c6002acb1d8559b20d7e9ccc3067fac85c4040a9a3a8722f4582467f941033'),
 'data-00001-of-00189.arrow': (493070048, 'f34d67fb78bf5f600b43e07adf591deb093665a913fe84e93a8f6d829caad886'),
}
METADATA = {
 'bundle_manifest.json': (232, '6ee1e1424a659272bac47f464f27aad7fbeb2444513ba04a8a7ad080f4f17a54'),
 'dataset_info.json': (1225, 'a27faefbeab9a0b920de5284a8af11cbc966a6ee7a372496fa7cd6d4f8047f41'),
 'mapping.json': (21485863, '6312cddfd703b94cfb534dee8ad5f8a6bdd04785f42b296fb726d1a2c4c5cc67'),
 'train.json': (18681026, 'f2b00814aad10af0601541b3a15b33a14d51b897c234de7938f0682d2609d8b8'),
}
HISTORY = Path('runs/data_prep')
HISTORY_PINS = {}
D = np.cos(np.pi / 32 * np.arange(8)[:, None] * (np.arange(32) + .5))


def sha(data):
 return hashlib.sha256(data).hexdigest()


def file_ref(path):
 h = hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
 return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': h.hexdigest()}


def pinned(path, expected):
 r = file_ref(path)
 if (r['bytes'], r['sha256']) != expected: raise ValueError(f'pinned source mismatch: {path}')
 return r


def signature(rgb):
 a = np.asarray(rgb.convert('L').resize((32, 32), Image.Resampling.BICUBIC), dtype=float)
 c = (D @ a @ D.T).ravel()
 return {'rgb_sha256': sha(rgb.tobytes()), 'phash': np.packbits(c > np.median(c[1:])).tobytes().hex()}


def normalize(rgb):
 w, h = rgb.size; scale = 448 / min(w, h)
 rgb = rgb.resize((round(w * scale), round(h * scale)), Image.Resampling.BICUBIC)
 x, y = (rgb.width - 448) // 2, (rgb.height - 448) // 2
 return rgb.crop((x, y, x + 448, y + 448))


def signatures(data):
 with Image.open(io.BytesIO(data)) as image:
  fmt, size = image.format, image.size
  rgb = image.convert('RGB'); raw = signature(rgb); canonical = normalize(rgb)
  normal = signature(canonical); b = io.BytesIO(); canonical.save(b, format='PNG')
 raw['file_sha256'] = sha(data); normal['file_sha256'] = sha(b.getvalue())
 return {'raw': raw, '448': normal, 'format': fmt, 'size': list(size)}


def process_row(item):
 row, shard, shard_row, global_row = item
 data = row.pop('image')
 if hashlib.md5(data).hexdigest() != row['md5'].lower(): raise ValueError(f"md5 mismatch: {row['image_path']}")
 s = signatures(data)
 if s['size'] != [row['width'], row['height']]: raise ValueError(f"size mismatch: {row['image_path']}")
 return {'path': row['image_path'], 'label': row['label'], 'generator': GEN, 'md5': row['md5'],
         'width': row['width'], 'height': row['height'], 'format': s['format'], 'raw': s['raw'],
         '448': s['448'], 'shard': shard, 'shard_row': shard_row, 'global_row': global_row}


def process_historical(item):
 path, expected = item
 s = signatures(Path(path).read_bytes())
 if any(s['raw'][k] != expected[k] for k in ('file_sha256','rgb_sha256','phash')):
  raise ValueError(f'historical image differs from registered signatures: {path}')
 return {'path': path, 'raw': s['raw'], '448': s['448']}


def ordered_map(func, items, workers):
 # Limit in-flight payloads explicitly; map() otherwise eagerly queues the entire stream.
 if workers == 1:
  yield from map(func, items); return
 with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
  pending = collections.deque()
  for item in items:
   pending.append(pool.submit(func, item))
   if len(pending) >= workers * 2: yield pending.popleft().result()
  while pending: yield pending.popleft().result()


def batches(paths, labels, mapping, info):
 expected_types = {'image_path': pa.string(), 'md5': pa.string(), 'width': pa.int64(),
                   'height': pa.int64(), 'image': pa.binary(), 'label': pa.int64(), 'generator': pa.int64()}
 global_row = 0; seen = set()
 for path in paths:
  local_row = 0
  with pa.memory_map(str(path), 'r') as source:
   stream = pa.ipc.open_stream(source)
   schema = stream.schema
   if set(schema.names) != set(expected_types) or any(schema.field(k).type != v for k, v in expected_types.items()):
    raise ValueError('unexpected Arrow schema')
   meta = json.loads((schema.metadata or {}).get(b'huggingface', b'{}'))
   features = meta.get('info', {}).get('features', {})
   if features != info['features']: raise ValueError('Arrow ClassLabel metadata differs from pinned dataset_info')
   for batch in stream:
    for offset in range(0, batch.num_rows, 16):
     for row in batch.slice(offset, 16).to_pylist():
      p = row['image_path']
      if p in seen or mapping.get(p) != global_row or labels.get(p) != row['label'] or row['generator'] != 4 or row['label'] not in (0, 1):
       raise ValueError(f'Arrow identity/label mismatch at {global_row}: {p}')
      seen.add(p)
      yield row, path.name, local_row, global_row
      local_row += 1; global_row += 1


def read_json(path):
 return json.loads(path.read_text(encoding='utf8'))


def read_jsonl(path):
 with path.open(encoding='utf8') as f:
  for line in f: yield json.loads(line)


def load_history(root, workers, exclusion_index=None):
 """Load optional historical fingerprint indices for deduplication against prior splits."""
 base = root / HISTORY
 refs = []
 historical = []
 if exclusion_index is not None:
  p = Path(exclusion_index)
  refs.append(file_ref(p))
  historical.extend(read_jsonl(p))
 elif (base / 'source-index.jsonl').exists() and (base / 'candidate-448-index.jsonl').exists():
  a = list(read_jsonl(base/'source-index.jsonl'))
  b = list(read_jsonl(base/'candidate-448-index.jsonl'))
  refs.extend([file_ref(base/'source-index.jsonl'), file_ref(base/'candidate-448-index.jsonl')])
  for raw, normal in zip(a, b):
   historical.append({'path':raw['path'], 'generator':raw['generator'], 'label':raw['label'], 'raw':raw, '448':normal})
 for r in historical:
  for kind in ('raw','448'):
   for key, n in (('file_sha256',64),('rgb_sha256',64),('phash',16)):
    value = r[kind][key]
    if len(value) != n or any(ch not in '0123456789abcdef' for ch in value): raise ValueError('malformed historical fingerprint')
 return historical, refs


def keys(h): return [(h >> (13*k)) & 8191 for k in range(4)] + [h >> 52]


def cluster(rows, historical):
 parent = list(range(len(rows))); matched = [set() for _ in rows]
 def find(i):
  while parent[i] != i:
   parent[i] = parent[parent[i]]; i = parent[i]
  return i
 def union(i,j): parent[find(j)] = find(i)
 exact = collections.defaultdict(dict)
 bands = {kind:[collections.defaultdict(list) for _ in range(5)] for kind in ('raw','448')}
 history_exact = collections.defaultdict(list)
 history_bands = {kind:[collections.defaultdict(list) for _ in range(5)] for kind in ('raw','448')}
 identity = collections.defaultdict(list); basename = collections.defaultdict(list)
 for j,r in enumerate(historical):
  if 'generator' in r: identity[(r['generator'],r['path'])].append(j)
  if r.get('label') == 0: basename[PurePosixPath(r['path']).name].append(j)
  for kind in ('raw','448'):
   s = r[kind]
   for field in ('file_sha256','rgb_sha256'): history_exact[(field,s[field])].append(j)
   for band,key in zip(history_bands[kind],keys(int(s['phash'],16))): band[key].append(j)
 for i,r in enumerate(rows):
  for j in identity.get((r['generator'],r['path']),[]): matched[i].add('identity:'+historical[j]['path'])
  if r['label'] == 0:
   for j in basename.get(PurePosixPath(r['path']).name,[]): matched[i].add('real-filename:'+historical[j]['path'])
  for kind in ('raw','448'):
   s = r[kind]
   for field in ('file_sha256','rgb_sha256'):
    key = (field,s[field])
    if key in exact: union(i,exact[key])
    else: exact[key] = i
    for j in history_exact.get(key,[]): matched[i].add(field+':'+historical[j]['path'])
   h = int(s['phash'],16); found = set(); old = set()
   for band,key in zip(bands[kind],keys(h)): found.update(band[key])
   for band,key in zip(history_bands[kind],keys(h)): old.update(band[key])
   for j in found:
    if (h ^ int(rows[j][kind]['phash'],16)).bit_count() <= 4: union(i,j)
   for j in old:
    if (h ^ int(historical[j][kind]['phash'],16)).bit_count() <= 4: matched[i].add(kind+'-phash:'+historical[j]['path'])
   for band,key in zip(bands[kind],keys(h)): band[key].append(i)
 # Same registered real source basename is an identity; do not group by class names.
 seen = {}
 for i,r in enumerate(rows):
  if r['label'] == 0:
   name = PurePosixPath(r['path']).name
   if name in seen: union(i,seen[name])
   else: seen[name] = i
 groups = collections.defaultdict(list)
 for i in range(len(rows)): groups[find(i)].append(i)
 return list(groups.values()), matched


def choose(rows, groups, matched, target):
 selected = {0:[], 1:[]}; counts = collections.Counter(); exclusions = []
 for name in ('excluded_total','excluded_historical','excluded_conflicting_label','eligible_0','eligible_1'): counts[name] = 0
 for group in groups:
  aliases = sorted(rows[i]['generator']+'|'+rows[i]['path'] for i in group)
  gid = 'genimage:'+sha('|'.join(aliases).encode('utf8'))
  labels = {rows[i]['label'] for i in group}
  reasons = sorted(set().union(*(matched[i] for i in group)))
  if reasons or len(labels) != 1:
   counts['excluded_total'] += 1
   if reasons: counts['excluded_historical'] += 1
   if len(labels) != 1: counts['excluded_conflicting_label'] += 1
   exclusions.append({'source_group_id':gid, 'aliases':aliases, 'historical_matches':reasons, 'conflicting_labels':len(labels)!=1})
   continue
  label = next(iter(labels)); counts[f'eligible_{label}'] += 1
  rep = min(group, key=lambda i: rows[i]['path'])
  rank = sha(('readout-causal-holdout-v1|'+gid).encode('utf8'))
  selected[label].append((rank,gid,rep,aliases))
 for label in (0,1): selected[label].sort(key=lambda x:(x[0],x[1]))
 if any(len(selected[k]) < target for k in (0,1)): return None, dict(counts), exclusions
 return selected[0][:target] + selected[1][:target], dict(counts), exclusions


def materialize(paths, selected, rows, out):
 needed = {(rows[i]['shard'], rows[i]['shard_row']): (rank,gid,i,aliases) for rank,gid,i,aliases in selected}
 records = {}
 for path in paths:
  local = 0
  with pa.memory_map(str(path), 'r') as source:
   for batch in pa.ipc.open_stream(source):
    for offset in range(batch.num_rows):
     key = (path.name,local); local += 1
     if key not in needed: continue
     rank,gid,i,aliases = needed[key]; old = rows[i]
     row = batch.slice(offset,1).to_pylist()[0]; data = row['image']
     if row['image_path'] != old['path'] or sha(data) != old['raw']['file_sha256']: raise ValueError('selected image changed on reread')
     with Image.open(io.BytesIO(data)) as image:
      rgb = normalize(image.convert('RGB')); buf = io.BytesIO(); rgb.save(buf,format='PNG')
     png = buf.getvalue()
     if sha(png) != old['448']['file_sha256']: raise ValueError('canonical image mismatch')
     relative = 'images/'+gid.split(':')[1]+'.png'
     (out/relative).write_bytes(png)
     records[gid] = {'source_group_id':gid,'label':old['label'],'image_path':relative,'source_path':old['path'],
       'source':'nebula/GenImage-arrow','source_revision':REVISION,'generator':GEN if old['label'] else 'real',
       'physical_generator':GEN,'source_shard':old['shard'],'source_shard_row':old['shard_row'],'source_global_row':old['global_row'],
       'source_md5':old['md5'],'width':old['width'],'height':old['height'],'format':old['format'],
       'original_sha256':old['raw']['file_sha256'],'original_rgb_sha256':old['raw']['rgb_sha256'],
       'processed_sha256':old['448']['file_sha256'],'canonical_rgb_sha256':old['448']['rgb_sha256'],
       'phash':old['raw']['phash'],'canonical_phash':old['448']['phash'],'selection_sha256':rank,
       'aliases':aliases,'exclusion_status':'no_match_in_bound_indices'}
 if len(records) != len(selected): raise ValueError('selected rows missing on reread')
 return [records[gid] for rank,gid,i,aliases in selected]


def execute(paths, labels, mapping, info, historical, refs, out, workers=8, target=300, fixture=False):
 # Only internal fixtures may supply a target or bypass public pinned boundary.
 out.mkdir(parents=True, exist_ok=False)
 rows = list(ordered_map(process_row, batches(paths,labels,mapping,info), workers))
 groups, matched = cluster(rows,historical)
 selected, counts, exclusions = choose(rows,groups,matched,target)
 label_counts = collections.Counter(r['label'] for r in rows)
 report = {'schema':'readout-causal-data-preparation-v01','status':'insufficient' if selected is None else ('synthetic_fixture' if fixture else 'complete'),
   'synthetic_fixture':fixture, 'source_revision':REVISION, 'inputs':refs, 'candidate_rows':len(rows),
   'labels':{'0':label_counts[0],'1':label_counts[1]}, 'candidate_groups':len(groups),
   'counts':counts,'selected_counts':{'0':target,'1':target} if selected else {'0':0,'1':0},
   'exclusion_coverage':'bound public historical exclusion indices' if len(historical) > 0 else 'unbound',
   'model_outputs_used':False, 'target_per_label':target, 'historical_index_records':len(historical),
   'workers':workers,'numpy_version':np.__version__,'pyarrow_version':pa.__version__}
 (out/'exclusions.json').write_text(json.dumps(exclusions,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 if selected is not None:
  (out/'images').mkdir(); manifest = materialize(paths,selected,rows,out)
  mp = out/'manifest.jsonl'; mp.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in manifest),encoding='utf8')
  report['manifest'] = file_ref(mp); report['manifest']['path'] = 'manifest.jsonl'
 report['exclusions'] = file_ref(out/'exclusions.json'); report['exclusions']['path'] = 'exclusions.json'
 (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
 return report


def run_real(args):
 root=args.project_root.resolve()
 paths=[args.shard_dir/n for n in SHARDS]
 refs=[pinned(p,SHARDS[p.name]) for p in paths]
 refs += [pinned(args.metadata_dir/n, expected) for n,expected in METADATA.items()]
 refs += [pinned(root/'outputs/readout-causal-plan-v01.md', (37647,'f9b734befd134f13c4c789213863bd69559fe371014814130eebbc4be9113211')),
          pinned(root/'outputs/readout-causal-design-freeze-v01.json', (6035,'61cadd06840f4891d07685b9d359912d7d66d0dd60e47ffc2a2afff5b991b992')),
          file_ref(root/'runs/readout-causal-impl-v01/implementation-contract-v01.md'),
          file_ref(root/'runs/readout-causal-impl-v01/user-scope-v01.json'),file_ref(Path(__file__).resolve())]
 meta={n:read_json(args.metadata_dir/n) for n in METADATA}; info=meta['dataset_info.json']
 manifest=meta['bundle_manifest.json']; labels=meta['train.json'][GEN]; mapping=meta['mapping.json']
 if manifest['generator'] != GEN or manifest['rows'] != 323997 or manifest['shards'] != 189 or len(labels) != 323997 or len(mapping) != 323997:
  raise ValueError('metadata aggregate mismatch')
 if set(labels) != set(mapping) or set(mapping.values()) != set(range(323997)) or collections.Counter(labels.values()) != {0:162000,1:161997}:
  raise ValueError('metadata identity or label inventory mismatch')
 if info['features']['label']['names'] != ['real','fake'] or info['features']['generator']['names'][4] != GEN:
  raise ValueError('metadata class labels mismatch')
 historical,history_refs=load_history(root,8,exclusion_index=args.exclusion_index); refs += history_refs
 if not historical:
  raise ValueError('Non-empty historical exclusion index required; pass --exclusion-index or use published results/manifests/t1_intervention_holdout.jsonl.gz')
 report=execute(paths,labels,mapping,info,historical,refs,args.output_dir,workers=8,target=300)
 print(json.dumps({'status':report['status'],'counts':report['counts']},ensure_ascii=False))
 return 0 if report['status']=='complete' else 2


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--shard-dir',type=Path,required=True); parser.add_argument('--metadata-dir',type=Path,required=True)
 parser.add_argument('--output-dir',type=Path,required=True); parser.add_argument('--project-root',type=Path,default=Path.cwd())
 parser.add_argument('--exclusion-index',type=Path,default=None,help='Path to historical fingerprint exclusion index JSONL')
 args=parser.parse_args()
 if args.output_dir.exists(): parser.error('output directory already exists; use a new path')
 try:
  return run_real(args)
 except (OSError, ValueError, KeyError, pa.ArrowException) as exc:
  args.output_dir.mkdir(parents=True,exist_ok=True)
  (args.output_dir/'failure.json').write_text(json.dumps({'status':'failed','error':str(exc),'type':type(exc).__name__,
      'complete_manifest':False},ensure_ascii=False,indent=2)+'\n',encoding='utf8')
  print(json.dumps({'status':'failed','error':str(exc)},ensure_ascii=False))
  return 2


if __name__ == '__main__':
 raise SystemExit(main())
