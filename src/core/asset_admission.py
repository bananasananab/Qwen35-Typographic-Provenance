"""Verify frozen auxiliary-asset index and record the U3-assets byte admission."""
import json,sys
from pathlib import Path
from score_helpers import sha,load_json
from workflow import approved,ref,save

HERE=Path(__file__).resolve().parent
INDEX_SHA='3aac0929cfd850446d1495ca000a4a0aafdf67a20f9af361b2b326da04e8d075'
ARCHIVE_SHA='ea5992455d5fcc523385873002510d81985eafa086fcea9fe9d74997b789cc43'
CLARIFICATION_SHA='e824fa046182f93c1d2c31ceaa91ea4df7d2f1d9247341c755f3a04853e0c787'
RUNTIME_COUNT=77

def outside(path,roots):
    path=Path(path).resolve()
    for root in roots:
        root=Path(root).resolve()
        if path.is_relative_to(root) or root.is_relative_to(path): raise ValueError('Asset tree overlaps main environment or scanned root')
    return path

def verify_index(index_path,aux_root,source_root):
    if sha(index_path)!=INDEX_SHA: raise ValueError('Frozen asset index mismatch')
    index=load_json(index_path)
    if index['archive_sha256']!=ARCHIVE_SHA: raise ValueError('Frozen asset archive identity mismatch')
    members=index['members']; audit=members.get('aux-assets-manifest.json')
    if audit is None or len(members)!=RUNTIME_COUNT+1: raise ValueError('Asset index member count mismatch')
    seen={}
    for name,expected in members.items():
        if name=='aux-assets-manifest.json': continue
        if name.startswith('assets/paddleocr-v5-mobile/') or name.startswith('assets/big-lama/'):
            root=Path(aux_root).resolve();rel=Path(name).relative_to('assets')
        elif name.startswith('third_party/lama/'):
            root=Path(source_root).resolve();rel=Path(name).relative_to('third_party/lama')
        else: raise ValueError('Unrecognized frozen asset member')
        target=(root/rel).resolve()
        if not target.is_relative_to(root) or not target.is_file() or target.stat().st_size!=expected['bytes'] or sha(target)!=expected['sha256']: raise ValueError('Frozen asset mismatch: '+name)
        seen[name]={'bytes':expected['bytes'],'sha256':expected['sha256']}
    if len(seen)!=RUNTIME_COUNT: raise ValueError('Frozen runtime asset count mismatch')
    return {'runtime_members':seen,'runtime_count':len(seen),'audit_metadata':{'member':'aux-assets-manifest.json','used_for_runtime':False,'bytes':audit['bytes'],'sha256':audit['sha256']}}

def validate_main(path,registered_sha):
    approved(path,registered_sha);obj=load_json(path)
    if obj.get('scope')!='main-ready' or obj.get('heldout_bytes')!='pending': raise ValueError('Main registration must remain main-ready / pending')
    if obj.get('clarification_sha256')!=CLARIFICATION_SHA or obj.get('base_plan_sha256')!='033649c166fc624c6f500b743f7f38cb6ed7709e7f0b602040a9b1f3cb7d636d': raise ValueError('Frozen plan or clarification identity mismatch')
    return obj

def validate_assets(path,registered_sha,main_path,main_sha):
    validate_main(main_path,main_sha);approved(path,registered_sha);obj=load_json(path)
    if obj.get('scope')!='assets-ready' or obj.get('heldout_bytes')!='verified' or obj.get('main_registration')!=ref(main_path) or obj.get('clarification_sha256')!=CLARIFICATION_SHA or obj.get('asset_index_sha256')!=INDEX_SHA or obj.get('runtime_count')!=RUNTIME_COUNT or len(obj.get('runtime_members',{}))!=RUNTIME_COUNT: raise ValueError('Asset registration does not bind main and frozen assets')
    if sha(obj['erase_config']['path'])!=obj['erase_config']['sha256']: raise ValueError('Registered erase configuration changed')
    return obj

def prepare(config,main_path,main_sha,out,counts):
    validate_main(main_path,main_sha)
    roots=list(config['asset_roots'])+[sys.prefix]
    image_root=outside(config['image_root'],roots);aux_root=outside(config['aux_root'],roots);source_root=outside(HERE/'third_party/lama',roots)
    ec=load_json(config['erase_config'])
    for key,expected in (('ocr_dir',aux_root/'paddleocr-v5-mobile'),('lama_dir',aux_root/'big-lama'),('lama_source',source_root)):
        if Path(ec[key]).resolve()!=expected.resolve(): raise ValueError('Erase runtime path differs from verified assets')
    for key,field in (('ocr','ocr_dir'),('lama','lama_dir'),('lama_source','lama_source')):
        if Path(ec['assets'][key]).resolve()!=Path(ec[field]).resolve(): raise ValueError('Erase asset mapping differs')
    heldout={}
    for split,count in counts.items():
        item=config['manifests'][split];path=Path(item['path'])
        if sha(path)!=item['sha256']: raise ValueError('Held-out manifest changed')
        rows=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
        if len(rows)!=count or len({row['id'] for row in rows})!=count: raise ValueError('Held-out manifest count')
        for row in rows:
            if row['split']!=split or Path(row['image_path']).name!=row['id']+'.png' or sha(image_root/(row['id']+'.png'))!=row['processed_sha256']: raise ValueError('Held-out byte mismatch')
        heldout[split]={'count':len(rows),'manifest_sha256':item['sha256']}
    index_path=HERE/'aux-source-hashes-v01.json';verified=verify_index(index_path,aux_root,source_root)
    result={'scope':'assets-ready','heldout_bytes':'verified','main_registration':ref(main_path),'clarification_sha256':CLARIFICATION_SHA,'asset_index_sha256':INDEX_SHA,'archive_sha256':ARCHIVE_SHA,'image_root':str(image_root),'aux_root':str(aux_root),'lama_source':str(source_root),'erase_config':ref(config['erase_config']),'heldout':heldout,**verified}
    save(out,result);return result
