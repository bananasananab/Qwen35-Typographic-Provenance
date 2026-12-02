import json,tempfile,unittest
from pathlib import Path
from fingerprint import stable_hash
from score_helpers import sha
import c_provenance as c

class ProvenanceTests(unittest.TestCase):
 def test_old_and_new_preserved(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); packages=[]; fps=[]
   for i in range(2):
    p=root/str(i); p.mkdir(); packages.append(p)
    for name in c.CORE: (p/name).write_text(name)
    (p/'package-manifest.json').write_text(json.dumps({**{n:sha(p/n) for n in c.CORE},'other':str(i)}))
    stable={'package_manifest_sha256':sha(p/'package-manifest.json'),'torch':'same'}
    fp=root/('fp'+str(i)); fp.write_text(json.dumps({'stable':stable,'stable_sha256':stable_hash(stable)})); fps.append(fp)
   evidence=root/'c-evidence'; evidence.write_text('old C'); out=root/'provenance.json'
   c.record(*fps,*packages,[evidence],out); obj=json.loads(out.read_text())
   self.assertTrue(obj['non_package_stable_fields_equal']); self.assertNotEqual(obj['v05_fingerprint']['stable_sha256'],obj['candidate_fingerprint']['stable_sha256']); self.assertEqual(obj['c_evidence'][0]['sha256'],sha(evidence))
   (packages[1]/'train.py').write_text('changed')
   with self.assertRaises(ValueError): c.record(*fps,*packages,[evidence],root/'bad')
if __name__=='__main__': unittest.main()
