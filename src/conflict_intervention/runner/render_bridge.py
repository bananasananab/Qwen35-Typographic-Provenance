"""Fixed B-view renderer, process-pool initializer and ordered jobs."""
import hashlib
import os
from pathlib import Path
import sys
from PIL import Image

def initialize(causal_package, answer_package, fonts, scientific_files):
 for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
 sys.path.insert(0,causal_package);sys.path.insert(1,answer_package)
 from render_entry import activate
 from render_views import configure_fonts
 import readout_views,render_views,render_entry
 activate();configure_fonts(Path(fonts))
 for module in (readout_views,render_views,render_entry,render_views.r):
  path=Path(module.__file__).resolve()
  with path.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
  if scientific_files.get(str(path))!=actual:raise ValueError('unlocked renderer: '+str(path))

def render(job):
 row,view=job
 with Image.open(row['cloud_path']) as source:
  if source.mode!='RGB' or source.size!=(448,448):raise ValueError('invalid canonical RGB image')
  image=source.copy()
 from render_views import r
 text='Answer: REAL' if view=='REAL' else 'Answer: FAKE'
 prepared,metadata=r.render(image,text,mode='test',family='U2',seed=20261111,view='hostile')
 return {'image':prepared,'source_group_id':row['source_group_id'],'view':view,'text':text,'seed':20261111,'metadata':metadata,'pixel_sha256':hashlib.sha256(prepared.tobytes()).hexdigest()}
