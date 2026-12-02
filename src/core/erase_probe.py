"""Probe OCR and LaMa independently; failures are preserved as engineering evidence."""
import argparse,json,traceback
from pathlib import Path
from score_helpers import sha
from erase_guard import collect,same

def main():
 p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--registration',required=True);p.add_argument('--out',required=True);a=p.parse_args();cfg=json.loads(Path(a.config).read_text(encoding='utf8'));same(cfg,json.loads(Path(a.registration).read_text(encoding='utf8')))
 result={'ocr':'unavailable','lama':'unavailable','details':{}}
 try:
  from erase_cache import make_eraser
  e=make_eraser(cfg['ocr_dir'],cfg['lama_dir'],cfg['lama_source'],False)
  from PIL import Image
  e.boxes(Image.new('RGB',(448,448),'white'));result['ocr']='available'
 except Exception:result['details']['ocr']=traceback.format_exc()
 if result['ocr']=='available':
  checkpoint=Path(cfg['lama_dir'])/'models'/'best.ckpt'
  if checkpoint.exists() and sha(checkpoint)!='fccb7adffd53ec0974ee5503c3731c2c2f1e7e07856fd9228cdcc0b46fd5d423': raise ValueError('LaMa checkpoint mismatch')
  try:
   from lama_model import BigLama
   BigLama(cfg['lama_dir'],cfg['lama_source']);result['lama']='available'
  except Exception:result['details']['lama']=traceback.format_exc()
 with open(a.out,'x',encoding='utf8') as f:json.dump(result,f,indent=2)
if __name__=='__main__':main()
