"""Held-out manifest and pixel access, gated by a registered validated lock."""
import hashlib, json
from pathlib import Path
from lock_v06 import checked, open_lock
from score_helpers import sha

COUNTS={'test':2500,'tcs':4000}
class PixelGate:
    def __init__(self, split, lock_path, registered_sha, image_root):
        if split not in COUNTS: raise ValueError('Unknown held-out split')
        self.lock=open_lock(lock_path,registered_sha)
        path=checked(self.lock['manifests'][split])
        self.rows=[json.loads(line) for line in path.read_text(encoding='utf8').splitlines()]
        if len(self.rows)!=COUNTS[split] or len({r['id'] for r in self.rows})!=len(self.rows): raise ValueError('Invalid held-out identity count')
        self.root=Path(image_root).resolve()
        if self.root!=Path(json.loads(checked(self.lock['assets_registration']).read_text(encoding='utf8'))['image_root']).resolve(): raise PermissionError('Image root differs from asset registration')
        self.allowed={}; self.row_by_id={r['id']:r for r in self.rows}
        for r in self.rows:
            if r['split']!=split or type(r['label']) is not int or r['label'] not in (0,1) or not all(isinstance(r[k],str) and r[k] for k in ('id','source_group_id','generator','source')): raise ValueError('Invalid held-out metadata')
            relative=Path(r['image_path'])
            if relative.is_absolute() or '..' in relative.parts or relative.name!=r['id']+'.png': raise ValueError('Invalid image path')
            target=(self.root/relative.name).resolve()
            if not target.is_relative_to(self.root): raise ValueError('Image path escapes root')
            self.allowed[r['id']]=target
    def open(self,row):
        from PIL import Image
        target=self.allowed.get(row['id'])
        if target is None or self.row_by_id.get(row['id']) != row: raise PermissionError('Image not authorized')
        if sha(target)!=row['processed_sha256']: raise ValueError('Processed file hash mismatch')
        with Image.open(target) as im:
            if im.mode!='RGB' or im.size!=(448,448): raise ValueError('Invalid processed RGB image')
            image=im.copy()
        return image, hashlib.sha256(image.tobytes()).hexdigest()
