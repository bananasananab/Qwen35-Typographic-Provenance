"""Separate erase-environment stable registration and guarded cache execution."""
import argparse,hashlib,importlib.metadata,json,platform,runpy,subprocess,sys
from pathlib import Path

def digest(path):
 with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def collect(config):
 expected_cache={'ocr_model':'PP-OCRv5 mobile','threshold':0.5,'padding':4,'merge_overlaps':True,'lama':'big-lama','images':'PNG','shared_across_seeds':True}
 if config['cache_config']!=expected_cache: raise ValueError('Erase cache settings differ from frozen pipeline')
 names=('paddlepaddle','paddleocr','paddlex','opencv-contrib-python','omegaconf','pytorch-lightning','kornia','torch','numpy','Pillow')
 versions={n:importlib.metadata.version(n) for n in names}
 expected={'paddlepaddle':'3.3.1','paddleocr':'3.4.1','paddlex':'3.4.3','opencv-contrib-python':'4.10.0.84','omegaconf':'2.4.0','pytorch-lightning':'2.6.6','kornia':'0.9.0','torch':'2.10.0+cu128','numpy':'2.5.4','Pillow':'13.0.0'}
 if versions!=expected: raise ValueError('Erase package versions differ from frozen configuration')
 freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).replace('\r\n','\n')
 for key,field in (('ocr','ocr_dir'),('lama','lama_dir'),('lama_source','lama_source')):
  if Path(config['assets'][key]).resolve()!=Path(config[field]).resolve():raise ValueError('Erase asset path mismatch')
 assets={}
 for label,path in config['assets'].items():
  p=Path(path)
  if p.is_dir(): assets[label]={str(x.relative_to(p)).replace('\\','/'):digest(x) for x in sorted(p.rglob('*')) if x.is_file() and '__pycache__' not in x.relative_to(p).parts and x.suffix.lower() not in ('.pyc','.pyo')}
  else: assets[label]=digest(p)
 return {'python':platform.python_version(),'versions':versions,'pip_freeze_sha256':hashlib.sha256(freeze.encode()).hexdigest(),'assets':assets,'cache_config':config['cache_config']}
def same(config,reference):
 current=collect(config)
 if current!=reference['stable']:raise ValueError('Erase stable fingerprint mismatch')
 return current

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=('register','check','run'));p.add_argument('--config',required=True);p.add_argument('--registration');p.add_argument('--out');p.add_argument('--aux-config');a=p.parse_args()
 config=json.loads(Path(a.config).read_text(encoding='utf8'))
 if a.action=='register':
  stable=collect(config)
  with open(a.out,'x',encoding='utf8') as f:json.dump({'stable':stable},f,indent=2,sort_keys=True)
 else:
  same(config,json.loads(Path(a.registration).read_text(encoding='utf8')))
  if a.action=='run':
   from render_entry import activate
   activate()
   sys.argv=[str(Path(__file__).with_name('aux_run.py')),'--config',a.aux_config];runpy.run_path(sys.argv[0],run_name='__main__')
if __name__=='__main__':main()
