"""Continue auxiliary test using a separately registered engineering bridge."""
import argparse, os
from pathlib import Path
from full_workflow import Full
from workflow import ref, save, cmd, approved
from stage import run as run_stage, validate_receipt, verify_package
from score_helpers import sha, load_json
from lock_v06 import open_lock

HERE=Path(__file__).resolve().parent

class Continuation(Full):
 def __init__(self,c,bridge,bridge_hash,lock_hash):
  super().__init__(c)
  approved(bridge,bridge_hash); self.bridge_ref=ref(bridge); self.bridge=load_json(bridge)
  b=self.bridge
  if b['lock_sha256']!=lock_hash or b['candidate_manifest_sha256']!=sha(HERE/'package-manifest.json'):raise ValueError('Bridge identity mismatch')
  verify_package(); lock=open_lock(self.lock,lock_hash)
  old=load_json(lock['fingerprint']['path']); new=load_json(b['candidate_fingerprint']['path'])
  if sha(b['candidate_fingerprint']['path'])!=b['candidate_fingerprint']['sha256']:raise ValueError('Candidate fingerprint changed')
  from fingerprint import stable_hash
  if any(x['stable_sha256']!=stable_hash(x['stable']) for x in (old,new)):raise ValueError('Invalid fingerprint')
  if old['stable']['package_manifest_sha256']!=lock['package_manifest']['sha256'] or new['stable']['package_manifest_sha256']!=b['candidate_manifest_sha256']:raise ValueError('Fingerprint package mismatch')
  a=dict(old['stable']); d=dict(new['stable']);a.pop('package_manifest_sha256');d.pop('package_manifest_sha256')
  if a!=d:raise ValueError('Non-package runtime changed')
  self.new_fp=b['candidate_fingerprint']['path'];self.new_stable=new['stable_sha256']
 def common(self,*args):
  c=super().common(*args);c['workers']=self.bridge['workers'];return c
 def stage(self,name,label,args,outputs,prereqs=()):
  directory=self.w/'stages';directory.mkdir(exist_ok=True)
  spec=directory/(label+'.spec.json');receipt=directory/(label+'.receipt.json')
  obj={'stage':name,'receipt':str(receipt),'outputs':[str(x) for x in outputs], 'prerequisites':[ref(x) for x in prereqs], 'asset_roots':self.c['asset_roots'],'command':args,
       'fingerprint':{'model':self.c['model'],'fonts':self.c['fonts'],'baseline':self.new_fp,'observed_output':str(directory/(label+'.fingerprint.json')),'stable_sha256':self.new_stable,'engineering_bridge':self.bridge_ref}}
  save(spec,obj);return run_stage(spec),receipt
 def stage_aux(self,label,kind,config,outputs,pre=(),erase=False):
  path=self.w/(label+'.config.json'); receipt=self.w/'stages'/(label+'.receipt.json')
  if receipt.exists():
   old=load_json(path);new=dict(config);old.pop('workers',None);new.pop('workers',None)
   if old!=new:raise ValueError('Existing stage config differs: '+label)
   r=validate_receipt(receipt)
   if r['stage']!=kind or {(str(Path(x['path']).resolve()),x['sha256']) for x in r['outputs']}!={(str(Path(x).resolve()),sha(x)) for x in outputs}:raise ValueError('Existing receipt output mismatch: '+label)
   if r['prerequisites']!=[ref(x) for x in pre]:raise ValueError('Existing prerequisite mismatch: '+label)
   return receipt
  return super().stage_aux(label,kind,config,outputs,pre,erase)

def main():
 p=argparse.ArgumentParser();p.add_argument('config');p.add_argument('--bridge',required=True);p.add_argument('--bridge-sha256',required=True);p.add_argument('--registration-sha256',required=True);p.add_argument('--lock-sha256',required=True);a=p.parse_args()
 if os.environ.get('GPU_WORKFLOW_LOCKED')!='1':raise ValueError('Run under the shared workflow flock')
 w=Continuation(load_json(a.config),a.bridge,a.bridge_sha256,a.lock_sha256)
 if w.bridge['workers'] not in (4,8):raise ValueError('Invalid worker count')
 w.aux_test(a.registration_sha256,a.lock_sha256)
if __name__=='__main__':main()
