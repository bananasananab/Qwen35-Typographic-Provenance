import json,unittest
from pathlib import Path
import asset_admission as aa
from score_helpers import sha

class FrozenIndexTests(unittest.TestCase):
 def test_bundled_frozen_index_and_runtime_sources(self):
  path=Path(aa.__file__).with_name('aux-source-hashes-v01.json');self.assertEqual(sha(path),aa.INDEX_SHA)
  index=json.loads(path.read_text(encoding='utf8'));self.assertEqual(index['archive_sha256'],aa.ARCHIVE_SHA);self.assertEqual(len(index['members'])-1,77)
  self.assertIn('aux-assets-manifest.json',index['members']);source=[(name,info) for name,info in index['members'].items() if name.startswith('third_party/lama/')]
  self.assertEqual(len(source),67)
  for name,info in source:
   target=Path(aa.__file__).parent/name;self.assertEqual(target.stat().st_size,info['bytes']);self.assertEqual(sha(target),info['sha256'])
if __name__=='__main__':unittest.main()
