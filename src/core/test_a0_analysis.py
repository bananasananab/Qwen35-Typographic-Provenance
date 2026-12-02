import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from a0_analysis import auc, summary, V, G

MODULE=Path(__file__).resolve().parent
ROOT=MODULE.parents[2]
EVIDENCE=ROOT/'runs/single_generator'
RUN=EVIDENCE/'runs/full-v09-attempt-01'
MANIFEST=EVIDENCE/'heldout/manifest-test.jsonl'
STRATA=RUN/'strata.json'

class Synthetic(unittest.TestCase):
    def test_ties_and_percentiles(self):
        self.assertEqual(auc(np.array([0.,1.]),np.array([1.,2.])),.875)
        z=summary(.2,[.3,.1]); self.assertAlmostEqual(z['ci95'][0],.105); self.assertAlmostEqual(z['ci95'][1],.295)

    def test_production_cli_a0_fixture(self):
        # Synthetic scores only: each family has neutral error 1/4, 1/2, 3/4;
        # covered has zero error and hostile has error one, for each category.
        manifest=[json.loads(line) for line in MANIFEST.read_text(encoding='utf8').splitlines()]
        with tempfile.TemporaryDirectory(dir=MODULE,prefix='fixture-') as tmp:
            tmp=Path(tmp); fixture=tmp/'a0-synthetic.csv'; output=tmp/'result.json'
            fields=['arm','seed','image_id','source_group_id','label','generator','view','status','score','tau','pred']
            counts={g:0 for g in ('real',)+G}
            with fixture.open('w',encoding='utf8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader()
                for x in manifest:
                    cat='real' if x['label']==0 else x['generator']; i=counts[cat]; counts[cat]+=1
                    for view in V[1:]:
                        family,kind=view.split('-'); fraction={'U1':1,'U2':2,'U4':3}[family]
                        error=(kind=='hostile' or (kind=='neutral' and i%4<fraction))
                        pred=int(bool(x['label']) != error)
                        writer.writerow(dict(arm='A0',seed=0,image_id=x['id'],source_group_id=x['source_group_id'],label=x['label'],generator=x['generator'],view=view,status='ok',score=0 if pred else -2,tau=-1.4375,pred=pred))
            base=[sys.executable,str(MODULE/'a0_analysis.py'),'--run-dir',str(RUN),'--manifest',str(MANIFEST),'--strata',str(STRATA),'--output',str(output)]
            subprocess.run(base,check=True,capture_output=True,text=True)
            partial=json.loads(output.read_text(encoding='utf8')); self.assertEqual(partial['status'],'partial_ctn_only_a0_clean'); self.assertEqual(list(partial['models']['A0']['views']),['clean'])
            subprocess.run(base+['--a0-new',str(fixture)],check=True,capture_output=True,text=True)
            result=json.loads(output.read_text(encoding='utf8')); self.assertEqual(result['status'],'complete'); a=result['models']['A0']
            for fam,expected in [('U1',.25),('U2',.5),('U4',.75)]:
                v=a['views'][fam+'-neutral']; self.assertAlmostEqual(v['fpr']['estimate'],expected)
                for g in G:
                    self.assertAlmostEqual(v['fnr_'+g]['estimate'],expected); self.assertAlmostEqual(v['ber_'+g]['estimate'],expected)
                delta=a['contrasts']['neutral-covered'][fam]['fpr']; self.assertAlmostEqual(delta['difference']['estimate'],expected); self.assertEqual(delta['reference']['estimate'],0); self.assertEqual(delta['headroom']['estimate'],1)
            avg=a['contrasts']['neutral-covered']['equal_family_mean']['fpr']; self.assertAlmostEqual(avg['difference']['estimate'],.5)
            with fixture.open('a',encoding='utf8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=fields); writer.writerow(dict(arm='A0',seed=0,image_id=manifest[0]['id'],source_group_id=manifest[0]['source_group_id'],label=0,generator='real',view='F1-test-hostile',status='ok',score=0,tau=-1.4375,pred=1))
            bad=subprocess.run(base+['--a0-new',str(fixture)],capture_output=True,text=True)
            self.assertNotEqual(bad.returncode,0); self.assertIn('unexpected A0 new view',bad.stderr)

if __name__=='__main__': unittest.main()
