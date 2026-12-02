"""Copy only train/val images by frozen manifest and validate each byte hash."""
import argparse,os,shutil
from pathlib import Path
from manifests import load_manifest,file_hash

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('--source-root',required=True);a.add_argument('--dest-root',required=True);x=a.parse_args()
    source=Path(x.source_root).resolve(); dest=Path(x.dest_root).resolve()
    if source==dest or dest.is_relative_to(source) or source.is_relative_to(dest): raise ValueError('Source and destination must not overlap')
    os.environ['TYPO_DATA_ROOT']=str(source)
    for split in ('train','val'):
        for row in load_manifest(split):
            src=Path(row['image_path']); dst=dest/src.relative_to(source)
            if file_hash(src)!=row['processed_sha256']: raise ValueError('Source hash mismatch '+str(src))
            dst.parent.mkdir(parents=True,exist_ok=True)
            if dst.exists():
                if file_hash(dst)!=row['processed_sha256']: raise FileExistsError(dst)
            else:
                with src.open('rb') as s, dst.open('xb') as d: shutil.copyfileobj(s,d)
                if file_hash(dst)!=row['processed_sha256']: raise ValueError('Copy hash mismatch '+str(dst))
    print('train/val copy verified')
if __name__=='__main__': main()
