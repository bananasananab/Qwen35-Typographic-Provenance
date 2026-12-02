import json,sys,tempfile,types,unittest
from pathlib import Path
import stage
from unittest.mock import patch
import render_entry,render_views
from PIL import ImageFont

class BasicEntryTests(unittest.TestCase):
 def tearDown(self):render_views.r.ImageFont=ImageFont
 def test_every_render_target_uses_basic_and_keeps_other_pillow_calls_untouched(self):
  for target in sorted(render_entry.TARGETS-{'full_checks.py'}):
   observed=[]
   def fake_truetype(font,size=10,index=0,encoding='',layout_engine=None):observed.append(layout_engine);return object()
   def execute(path,run_name):
    render_views.r.ImageFont.truetype('font',20)
    ImageFont.truetype('other',20)
   with self.subTest(target=target),patch('PIL.ImageFont.truetype',side_effect=fake_truetype),patch('render_entry.runpy.run_path',side_effect=execute),patch.object(sys,'argv',['render_entry.py',target]):render_entry.main()
   self.assertEqual(observed,[ImageFont.Layout.BASIC,None])
 def test_full_checks_direct_imagefont_is_scoped(self):
  import full_checks
  original=full_checks.ImageFont
  def check():self.assertIs(full_checks.ImageFont,render_views.r.ImageFont);self.assertIsNot(full_checks.ImageFont,ImageFont)
  try:
   with patch.object(full_checks,'main',side_effect=check),patch.object(sys,'argv',['render_entry.py','full_checks.py']):render_entry.main()
  finally:full_checks.ImageFont=original
 def test_stage_wraps_main_and_erase_interpreters(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);asset=root/'asset';asset.mkdir()
   for interpreter,target in (('main-python','train.py'),('erase-python','erase_guard.py')):
    output=root/(target+'.out');receipt=root/(target+'.receipt');spec=root/(target+'.spec')
    spec.write_text(json.dumps({'stage':'test','receipt':str(receipt),'outputs':[str(output)],'prerequisites':[],'asset_roots':[str(asset)],'fingerprint':{},'command':[interpreter,str(root/target),'run']}))
    def invoke(command,check=False):
     self.assertEqual(command[0],interpreter);self.assertEqual(Path(command[1]).name,'render_entry.py');self.assertEqual(command[2],target);output.write_text('ok');return types.SimpleNamespace(returncode=0)
    with patch('stage.verify_package'),patch('stage.fingerprint_check'),patch('stage.gpu_name',return_value=None),patch('stage.subprocess.run',side_effect=invoke):self.assertEqual(stage.run(spec),0)
    recorded=json.loads(receipt.read_text());self.assertEqual(Path(recorded['command'][1]).name,'render_entry.py')
if __name__=='__main__':unittest.main()
