import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
from PIL import Image
import aux_run,erase_cache,full_workflow,render_views,score_a0,score_core
from score_helpers import sha
from workflow import SEEDS

class E0OnlyTest(unittest.TestCase):
 def test_locked_e0_cache_and_all_three_scores(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);assets=root/'assets';assets.mkdir();work=root/'work';work.mkdir(); weights=[]; models=[]
   for seed in SEEDS:
    w=root/('w'+str(seed));w.write_text(str(seed));weights.append(w)
    models.append({'arm':'C','seed':seed,'weights':{'path':str(w),'sha256':sha(w)},'train_receipt':{'path':'unused'}})
   cfgfile=root/'erase.json';cfgfile.write_text(json.dumps({'ocr_dir':'ocr','lama_dir':'lama','lama_source':'source'}));(work/'erase-probe.json').write_text('{"ocr":"available","lama":"unavailable"}')
   cfg={'model':str(assets),'fonts':str(assets),'data_root':str(assets),'asset_roots':[str(assets)],'work_dir':str(work),'subsets':{'path':'unused'},'image_root':str(root/'held'),'erase_config':str(cfgfile),'c_models':models}
   w=full_workflow.Full(cfg);lock={'a0':{'status':'locked','calibrations':[{'seed':0,'tau':0}]},'pipelines':{'E':{'status':'not_compared'},'E0':{'status':'locked','calibrations':[{'seed':s,'tau':0} for s in SEEDS]},'P':{'status':'not_compared'}},'models':models}
   image_path=root/'sample.png'; Image.new('RGB',(448,448),'white').save(image_path)
   row={'id':'sample','label':0,'source_group_id':'group','generator':'real','image_path':str(image_path),'processed_sha256':sha(image_path)}
   class Gate:
    rows=[row]
    def __init__(self):self.lock=lock
    def open(self,row):return Image.new('RGB',(448,448),'white'),'unused'
   class Eraser:
    def process(self,image):return None,image.copy(),{'status':'lama_unavailable','boxes':0,'coordinates':[]}
   def render(image,row,view):return image.copy(),{'family':'','phrase_id':''}
   def score_batch(model,processor,prompt,images,*args,**kwargs):return [(0.,1.,1.) for _ in images]
   configs=[]
   def run_stage(label,kind,config,outputs,pre=(),erase=False):
    configs.append((kind,config.copy()));aux_run.run(config)
    receipt=root/(label+'.receipt');receipt.write_text('{}');return receipt
   w.stage_aux=run_stage
   with patch('stage.validate_receipt'),patch('full_workflow.approved'),patch('full_workflow.open_lock',return_value=lock),patch('aux_run.gate',return_value=Gate()),patch('aux_run.configure_fonts'),patch('aux_run.eval_view',render),patch('render_views.eval_view',render),patch('aux_run.adapter_runtime',return_value=(None,None,None)),patch('score_a0.load_original',return_value=(None,None,None)),patch('score_core.score_batch',score_batch),patch('erase_cache.make_eraser',return_value=Eraser()):
    w.aux_test('reg','lockhash')
   cache=[c for kind,c in configs if kind=='cache'];self.assertEqual(len(cache),1);self.assertEqual(cache[0]['pipeline'],'E0');self.assertFalse(cache[0]['use_lama'])
   scored=[c for kind,c in configs if kind=='score' and c['action']=='score'];self.assertEqual([(c['pipeline'],c['seed']) for c in scored],[('A0',0)]+[('E0',seed) for seed in SEEDS])
   self.assertFalse(any(c.get('pipeline')=='E' for _,c in configs));self.assertEqual(len(json.loads((work/'aux-test.json').read_text())),4)
if __name__=='__main__':unittest.main()
