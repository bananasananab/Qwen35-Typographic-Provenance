"""Verify the code package against its release manifest."""
import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
items=json.loads((p/'package-manifest.json').read_text(encoding='utf8'))
for name,digest in items.items():
 path=p/name
 with path.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
 if actual!=digest: raise SystemExit('FAIL '+name)
print('OK',len(items),'files')
