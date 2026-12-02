import importlib.util,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import erase_guard
import aux_run,erase_cache
from PIL import Image

class EraseFingerprintTests(unittest.TestCase):
 def test_separate_env_fingerprint_and_config(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); dirs={}
   for k in ('ocr','lama','lama_source'):
    q=p/k;q.mkdir();(q/'asset').write_text(k);dirs[k]=str(q)
   c={'ocr_dir':dirs['ocr'],'lama_dir':dirs['lama'],'lama_source':dirs['lama_source'],'assets':dirs,'cache_config':{'ocr_model':'PP-OCRv5 mobile','threshold':.5,'padding':4,'merge_overlaps':True,'lama':'big-lama','images':'PNG','shared_across_seeds':True}}
   versions={'paddlepaddle':'3.3.1','paddleocr':'3.4.1','paddlex':'3.4.3','opencv-contrib-python':'4.10.0.84','omegaconf':'2.4.0','pytorch-lightning':'2.6.6','kornia':'0.9.0','torch':'2.10.0+cu128','numpy':'2.5.4','Pillow':'13.0.0'}
   with patch('erase_guard.importlib.metadata.version',side_effect=versions.get),patch('erase_guard.subprocess.check_output',return_value='pinned==1\n'):
    stable=erase_guard.collect(c);erase_guard.same(c,{'stable':stable});(p/'ocr'/'asset').write_text('changed')
    with self.assertRaises(ValueError):erase_guard.same(c,{'stable':stable})
    c['cache_config']['threshold']=.4
    with self.assertRaises(ValueError):erase_guard.collect(c)
 def test_import_bytecode_does_not_change_registration(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);dirs={}
   for key in ('ocr','lama','lama_source'):
    q=p/key;q.mkdir();(q/'asset').write_text(key);dirs[key]=str(q)
   source=p/'lama_source'/'fixture_module.py';source.write_text('value = 7\n')
   config={'ocr_dir':dirs['ocr'],'lama_dir':dirs['lama'],'lama_source':dirs['lama_source'],'assets':dirs,'cache_config':{'ocr_model':'PP-OCRv5 mobile','threshold':.5,'padding':4,'merge_overlaps':True,'lama':'big-lama','images':'PNG','shared_across_seeds':True}}
   versions={'paddlepaddle':'3.3.1','paddleocr':'3.4.1','paddlex':'3.4.3','opencv-contrib-python':'4.10.0.84','omegaconf':'2.4.0','pytorch-lightning':'2.6.6','kornia':'0.9.0','torch':'2.10.0+cu128','numpy':'2.5.4','Pillow':'13.0.0'}
   cfg=p/'config.json';cfg.write_text(json.dumps(config));registered=p/'registered.json';aux=p/'aux.json';cache=p/'cache'
   aux_config={'action':'cache','pipeline':'E0','seed':20261111,'split':'val','data_root':str(p),'fonts':str(p),'out':str(cache),'ocr_dir':dirs['ocr'],'lama_dir':dirs['lama'],'lama_source':dirs['lama_source'],'use_lama':False};aux.write_text(json.dumps(aux_config))
   class Gate:
    rows=[{'id':'fixture','label':0}]
    def open(self,row):return Image.new('RGB',(448,448),'white'),'rgb'
   class Eraser:
    def process(self,image):return None,image.copy(),{'status':'lama_unavailable','boxes':0,'coordinates':[]}
   def render(image,row,view):return image.copy(),{}
   with patch('erase_guard.importlib.metadata.version',side_effect=versions.get),patch('erase_guard.subprocess.check_output',return_value='pinned==1\n'),patch.object(sys,'dont_write_bytecode',False):
    with patch.object(sys,'argv',['erase_guard.py','register','--config',str(cfg),'--out',str(registered)]):erase_guard.main()
    spec=importlib.util.spec_from_file_location('fixture_module',source);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    self.assertTrue(list((source.parent/'__pycache__').glob('*.pyc')))
    with patch.object(sys,'argv',['erase_guard.py','check','--config',str(cfg),'--registration',str(registered)]):erase_guard.main()
    with patch('erase_guard.runpy.run_path',side_effect=lambda _,**kwargs:aux_run.run(aux_config)) as runner,patch('aux_run.gate',return_value=Gate()),patch('aux_run.configure_fonts'),patch('aux_run.eval_view',render),patch('erase_cache.make_eraser',return_value=Eraser()),patch.object(sys,'argv',['erase_guard.py','run','--config',str(cfg),'--registration',str(registered),'--aux-config',str(aux)]):erase_guard.main();runner.assert_called_once()
    self.assertTrue((cache/'manifest.json').is_file())
    source.write_text('value = 8\n')
    with self.assertRaises(ValueError):erase_guard.same(config,json.loads(registered.read_text()))
if __name__=='__main__':unittest.main()
