"""CPU-only asset and dependency check; never loads model or image pixels."""
import argparse, importlib, json, os, sys
from pathlib import Path
from manifests import file_hash,load_manifest,verify_images
HERE=Path(__file__).resolve().parent

def verify_model(directory):
    hashes=json.loads((HERE/'model-hashes.json').read_text(encoding='utf8'))
    for name,digest in hashes.items():
        p=Path(directory)/name
        if not p.is_file() or file_hash(p)!=digest: raise ValueError('Missing or mismatched model file: '+str(p))

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--model',required=True);a.add_argument('--data-root',required=True);a.add_argument('--fonts',required=True);a.add_argument('--hash-images',action='store_true'); x=a.parse_args()
    failures=[]
    def check(name,fn):
        try: print('OK',name,fn() or '')
        except Exception as e: failures.append(name); print('FAIL',name,str(e),file=sys.stderr)
    for mod in ('numpy','PIL','torch','transformers'):
        check('import '+mod,lambda mod=mod:getattr(importlib.import_module(mod),'__version__','ok'))
    check('model',lambda:verify_model(x.model))
    def fonts():
        lex=json.loads((HERE/'lexicon.json').read_text(encoding='utf8'))
        for key,name in {'dejavu':'DejaVuSans.ttf','arial':'arial.ttf','consolas-bold':'consolab.ttf','microsoft-yahei':'msyh.ttc'}.items():
            p=Path(x.fonts)/name
            if not p.is_file() or file_hash(p)!=lex['fonts'][key]['sha256']: raise ValueError('Missing or mismatched font '+str(p))
    check('fonts',fonts);os.environ['TYPO_DATA_ROOT']=x.data_root
    for split in ('train','val'):
        def data(split=split):
            rows=load_manifest(split)
            for r in rows:
                if not Path(r['image_path']).is_file(): raise ValueError('Missing '+r['image_path'])
            if x.hash_images: verify_images(rows)
            return len(rows)
        check(split,data)
    if failures: raise SystemExit(1)
if __name__=='__main__': main()
