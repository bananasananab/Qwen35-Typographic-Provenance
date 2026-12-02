"""Execute all registered direct held-out runs with per-stage receipts."""
import argparse, os
from pathlib import Path
from workflow import SEEDS, cmd, load, approved
from tn_workflow import TNWorkflow
from lock_v06 import open_lock

class TestWorkflow(TNWorkflow):
    def run_test(self, lock_path, lock_hash, image_root, registration_hash):
        approved(self.reg,registration_hash)
        lock=open_lock(lock_path,lock_hash)
        if lock['fingerprint']['sha256'] != __import__('stage').digest(self.fp): raise ValueError('Lock and registered fingerprint differ')
        root=Path(image_root).resolve(); roots=[Path(x).resolve() for x in self.c['asset_roots']]
        if any(root.is_relative_to(x) or x.is_relative_to(root) for x in roots): raise ValueError('Held-out root must be outside scanned assets')
        for split in ('test','tcs'):
            for arm in ('C','T','N'):
                for seed in SEEDS:
                    item=next(x for x in lock['models'] if (x['arm'],x['seed'])==(arm,seed))
                    label=f'{split}-{arm.lower()}-{seed}'; out=self.w/label; replay=self.w/(label+'-replay.json')
                    common=['--model',self.c['model'],'--fonts',self.c['fonts'],'--weights',item['weights']['path'],'--fingerprint',self.fp,'--lock',lock_path,'--lock-sha256',lock_hash,'--image-root',root,'--arm',arm,'--seed',seed,'--split',split]
                    rc,sr=self.stage('score',label,cmd('score_test.py','score',*common,'--out',out),[out/'scores.csv',out/'sidecar.json',out/'rgb-hashes.json'])
                    if rc: raise RuntimeError('Held-out scoring failed')
                    rc,_=self.stage('replay',label+'-replay',cmd('score_test.py','replay',*common,'--formal-dir',out,'--out',replay),[replay],[sr])
                    if rc: raise RuntimeError('Held-out replay failed')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('config'); p.add_argument('--lock',required=True); p.add_argument('--lock-sha256',required=True); p.add_argument('--registration-sha256',required=True); p.add_argument('--image-root',required=True); a=p.parse_args()
    if os.environ.get('GPU_WORKFLOW_LOCKED')!='1': raise ValueError('Use run-test.sh and shared flock')
    TestWorkflow(load(a.config)).run_test(a.lock,a.lock_sha256,a.image_root,a.registration_sha256)
if __name__=='__main__': main()
