"""Orchestrate preregistered C workflow under a single flock."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from stage import digest, run as run_stage, validate_receipt, reject_heldout

HERE = Path(__file__).resolve().parent
ORDER = ((16, 1), (32, 1), (64, 1), (64, 2), (32, 2), (16, 2))
SEEDS = (20261111, 20261112, 20261113)
OLD_HASH = '0cb7f1dc2dede4f50497bf92c13204ce1504db514d0c746ae19ad2c936f7c1e9'

def load(p): return json.loads(Path(p).read_text(encoding='utf8'))
def ref(p): return {'path': str(Path(p).resolve()), 'sha256': digest(p)}
def save(p, obj):
    with Path(p).open('x', encoding='utf8') as f: json.dump(obj, f, indent=2, allow_nan=False)
def cmd(name, *args): return [sys.executable, str(HERE/name), *map(str,args)]
def call(name, *args): subprocess.run(cmd(name,*args),check=True)
def approved(path, value):
    if not value or digest(path) != value: raise ValueError('Missing or incorrect coordinator registration hash')

class Workflow:
    def __init__(self,cfg):
        self.c=cfg
        for k in ('model','fonts','data_root','work_dir','old_c_path'):
            if not Path(cfg[k]).is_absolute(): raise ValueError('Absolute paths required')
        if not cfg.get('asset_roots') or any(not Path(x).is_absolute() for x in cfg['asset_roots']): raise ValueError('Absolute asset roots required')
        self.w=Path(cfg['work_dir']); self.fp=self.w/'fingerprint.json'; self.reg=self.w/'registration.json'; self.decision=self.w/'batch-decision.json'
    def stage(self,name,label,args,outputs,prereqs=()):
        directory=self.w/'stages'; directory.mkdir(exist_ok=True)
        spec=directory/(label+'.spec.json'); receipt=directory/(label+'.receipt.json')
        obj={'stage':name,'receipt':str(receipt),'outputs':[str(x) for x in outputs], 'prerequisites':[ref(x) for x in prereqs],
             'asset_roots':self.c['asset_roots'],'command':args,
             'fingerprint':{'model':self.c['model'],'fonts':self.c['fonts'],'baseline':str(self.fp),'observed_output':str(directory/(label+'.fingerprint.json')),'stable_sha256':load(self.reg)['stable_fingerprint_sha256']}}
        save(spec,obj); return run_stage(spec),receipt
    def base(self): return ['--model',self.c['model'],'--data-root',self.c['data_root'],'--fonts',self.c['fonts']]
    def prepare(self):
        self.w.mkdir(parents=True,exist_ok=False)
        roots=[Path(p).resolve() for p in self.c['asset_roots']]
        for path in (self.c['model'], self.c['fonts'], self.c['data_root'], str(Path(self.c['old_c_path']).parent)):
            if not any(Path(path).resolve().is_relative_to(root) for root in roots): raise ValueError('Asset path outside scanned roots')
        reject_heldout(roots)
        call('verify-package.py'); call('preflight.py',*self.base(),'--hash-images')
        call('cpu_checks.py','--model',self.c['model'],'--data-root',self.c['data_root'],'--out',self.w/'cpu-check.json')
        call('fingerprint.py','--model',self.c['model'],'--fonts',self.c['fonts'],'--out',self.fp)
        save(self.reg,{'stable_fingerprint_sha256':load(self.fp)['stable_sha256'],'package_sha256':digest(HERE/'package-manifest.json'),
             'old_c_weights':{'path':self.c['old_c_path'],'sha256':OLD_HASH},'formal_c':'newly trained three-seed C; old C descriptive only',
             'batch_policy':'16r1,32r1,64r1,64r2,32r2,16r2; total rows / total synchronized score seconds including CSV write; 0.001 second ROUND_HALF_UP tie then smaller B; 32/64 OOM or reserved >90% eliminate; b16 resource failure and identity/nonfinite/repeat mismatch hard stop; shifts after decision registration are descriptive only',
             'cross_environment':'after passing new C gate, seed 20261111 only, descriptive without tolerance',
             'stop':'all seeds BER <= .20, FPR and FNR <= .30; any fail stops; no post-gate rescue or automatic T/N/test'})
        print('Register registration SHA256:',digest(self.reg))
    def adapter(self):
        p=Path(self.c['old_c_path'])
        if p.exists():
            if digest(p)!=OLD_HASH: raise ValueError('Old adapter hash mismatch')
            return ['--weights',p]
        return ['--no-adapter','--old-weights',p,'--registration',self.reg]
    def diag(self,registration_hash,decision_hash):
        approved(self.reg,registration_hash)
        common=[*self.base(),*self.adapter(),'--seed',20261111,'--fingerprint',self.fp]
        if decision_hash is None:
            from batch_compare import checked_run, compare
            from score_helpers import fixed_ids
            entries=[]
            for b,r in ORDER:
                label=f'b{b}-r{r}'; out=self.w/label
                rc,receipt=self.stage('diagnostic',label,cmd('score.py',*common,'--batch-size',b,'--out',out),[out/'metadata.json'])
                meta=load(out/'metadata.json') if (out/'metadata.json').exists() else {}
                if rc and not (b in (32,64) and meta.get('exit_status')=='oom'): raise RuntimeError('Diagnostic hard stop: '+label)
                if not rc and b==16 and meta['peak_reserved_bytes']*10>meta['total_memory_bytes']*9: raise RuntimeError('b16 memory hard stop')
                if not rc:
                    checked_run(out,fixed_ids(),b)
                    prior=next((x for x in entries if x['batch_size']==b),None)
                    if prior and load(Path(prior['path'])/'metadata.json').get('exit_status')=='ok' and not compare(prior['path'],out,fixed_ids(),b,b)['logits_bitwise_equal']:
                        raise RuntimeError('Repeated logits differ: '+label)
                entries.append({'batch_size':b,'repeat':r,'path':str(out),'receipt':ref(receipt)})
            runs=self.w/'batch-runs.json'; save(runs,entries)
            call('batch_decide.py','--runs',runs,'--ids',HERE/'val-ids.json','--registration',self.reg,'--out',self.decision)
            print('Register decision SHA256:',digest(self.decision)); return
        approved(self.decision,decision_hash); d=load(self.decision); entries=load(self.w/'batch-runs.json')
        for e in entries:
            if digest(e['receipt']['path'])!=e['receipt']['sha256']: raise ValueError('Diagnostic receipt changed')
        from score_helpers import fixed_ids
        for b in (16,32,64):
            if str(b) in d['eliminated']: continue
            label=f'b{b}-shift'; ids=fixed_ids(); shifted=self.w/(label+'-ids.json'); save(shifted,ids[b//2:]+ids[:b//2]); out=self.w/label
            rc,_=self.stage('shift',label,cmd('score.py',*common,'--batch-size',b,'--ids',shifted,'--out',out),[out/'scores.csv',out/'metadata.json'])
            if rc: raise RuntimeError('Shift failed')
            original=next(x['path'] for x in entries if x['batch_size']==b and x['repeat']==1)
            call('batch_compare.py','--ids',HERE/'val-ids.json','--reference',original,'--comparison',out,'--reference-batch',b,'--comparison-batch',b,'--shifted','--out',self.w/(label+'-comparison.json'))
        out=self.w/'smoke-30'; memory=self.w/'smoke-memory.json'
        rc,_=self.stage('smoke','smoke-30',cmd('train_wrapper.py','--memory-out',memory,'--arm','C','--seed',20261111,'--steps',1250,*self.base(),'--out',out,'--stop-after',30),[out/'partial-weights.pt',out/'checkpoint.pt',out/'checkpoint.sha256',out/'train-log.jsonl',memory])
        if rc: raise RuntimeError('Smoke failed')
        self.check_smoke(out, memory)
    def check_smoke(self,out,memory):
        from schedule import make_schedule
        rows=[json.loads(x) for x in (HERE/'manifest-train.jsonl').read_text(encoding='utf8').splitlines()]
        order,_=make_schedule(rows,20261111)
        records=[json.loads(x) for x in (out/'train-log.jsonl').read_text(encoding='utf8').splitlines()]
        if len(records)!=30 or load(memory)['status']!='ok' or digest(out/'checkpoint.pt')!=(out/'checkpoint.sha256').read_text().strip(): raise ValueError('Invalid smoke evidence')
        for i,r in enumerate(records):
            expected=order[i*8:(i+1)*8]
            if r['step']!=i+1 or not all(math.isfinite(r[k]) for k in ('loss','grad_norm','seconds')) or r['grad_norm']<=0 or r['seconds']<0 or [x['index'] for x in r['schedule']]!=expected or [x['id'] for x in r['schedule']]!=[rows[j]['id'] for j in expected]: raise ValueError('Invalid smoke training log')
        save(self.w/'smoke-check.json',{'status':'pass','log_sha256':digest(out/'train-log.jsonl'),'memory_sha256':digest(memory),'checkpoint_sha256':digest(out/'checkpoint.pt')})
    def new_c(self,registration_hash,decision_hash):
        approved(self.reg,registration_hash); approved(self.decision,decision_hash)
        validate_receipt(self.w/'stages'/'smoke-30.receipt.json')
        if load(self.w/'smoke-check.json')['status']!='pass': raise ValueError('Smoke verification missing')
        self.check_smoke_existing()
        b=load(self.decision)['batch_star']; items={}
        for seed in SEEDS:
            label=f'c-{seed}'; train=self.w/(label+'-train'); val=self.w/(label+'-val'); replay=self.w/(label+'-replay.json'); weight=train/'weights.pt'
            rc,tr=self.stage('train',label+'-train',cmd('train.py','--arm','C','--seed',seed,'--steps',1250,*self.base(),'--out',train),[weight,train/'train-log.jsonl'])
            if rc: raise RuntimeError('Training failed')
            common=[*self.base(),'--weights',weight,'--seed',seed,'--batch-size',b,'--train-receipt',tr,'--registration',self.reg,'--decision',self.decision,'--fingerprint',self.fp]
            rc,sr=self.stage('score',label+'-val',cmd('score.py',*common,'--formal-val','--out',val),[val/'scores.csv',val/'sidecar.json',val/'metadata.json'],[tr])
            if rc: raise RuntimeError('Formal scoring failed')
            rc,rr=self.stage('replay',label+'-replay',cmd('replay.py',*common,'--formal-dir',val,'--out',replay),[replay],[tr,sr])
            if rc: raise RuntimeError('Replay failed')
            items[str(seed)]={'weights':ref(weight),'prediction':ref(val/'scores.csv'),'sidecar':ref(val/'sidecar.json'),'replay':ref(replay),'train_receipt':ref(tr),'score_receipt':ref(sr),'replay_receipt':ref(rr)}
        reg=load(self.reg); conf=self.w/'gate-config.json'
        save(conf,{'run_id':'typo-defense-c-v01','batch_size':b,'stable_fingerprint_sha256':reg['stable_fingerprint_sha256'],'package_sha256':reg['package_sha256'],'registration':ref(self.reg),'decision':ref(self.decision),'seeds':items})
        rc,_=self.stage('gate','development-gate',cmd('dev_gate.py','--config',conf,'--out',self.w/'development-gate.json'),[self.w/'development-gate.json'],[items[str(s)]['replay_receipt']['path'] for s in SEEDS])
        if rc: raise RuntimeError('Development gate failed or invalid; stop')
        print('Stop for independent recalculation and review')
    def check_smoke_existing(self):
        check=load(self.w/'smoke-check.json'); out=self.w/'smoke-30'
        for field,path in [('log_sha256',out/'train-log.jsonl'),('memory_sha256',self.w/'smoke-memory.json'),('checkpoint_sha256',out/'checkpoint.pt')]:
            if check[field]!=digest(path): raise ValueError('Smoke evidence changed')

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=('prepare','diag','new-c')); p.add_argument('config'); p.add_argument('--registration-sha256'); p.add_argument('--decision-sha256'); a=p.parse_args()
    if os.environ.get('GPU_WORKFLOW_LOCKED')!='1': raise ValueError('Use run-c.sh and shared flock')
    w=Workflow(load(a.config))
    if a.action=='prepare': w.prepare()
    elif a.action=='diag': w.diag(a.registration_sha256,a.decision_sha256)
    else: w.new_c(a.registration_sha256,a.decision_sha256)

if __name__=='__main__': main()
