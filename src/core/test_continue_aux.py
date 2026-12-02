import json,tempfile,unittest
from pathlib import Path
from continue_aux import Continuation
from workflow import ref
class ContinueTests(unittest.TestCase):
 def test_reuses_verified_receipt_and_rejects_config_or_artifact_change(self):
  with tempfile.TemporaryDirectory() as d:
   w=Continuation.__new__(Continuation);w.w=Path(d);(w.w/'stages').mkdir()
   output=w.w/'out';output.write_text('original');config={'action':'score','out':str(output),'workers':4}
   (w.w/'x.config.json').write_text(json.dumps({k:v for k,v in config.items() if k!='workers'}))
   receipt=w.w/'stages'/'x.receipt.json'
   receipt.write_text(json.dumps({'status':'ok','exit_code':0,'stage':'score','outputs':[ref(output)],'prerequisites':[]}))
   self.assertEqual(w.stage_aux('x','score',config,[output]),receipt)
   with self.assertRaises(ValueError):w.stage_aux('x','score',{**config,'action':'score-replay'},[output])
   output.write_text('changed')
   with self.assertRaises(ValueError):w.stage_aux('x','score',config,[output])
if __name__=='__main__':unittest.main()
