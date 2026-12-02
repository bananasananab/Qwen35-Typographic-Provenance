"""Candidate T/N workflow; requires reviewed registration and exclusive run-c.sh lock."""
import argparse, os
from pathlib import Path
from workflow import Workflow, SEEDS, cmd, load, save, approved

class TNWorkflow(Workflow):
    def __init__(self,cfg):
        self.c=cfg
        for k in ("model","fonts","data_root","work_dir"):
            if not Path(cfg[k]).is_absolute(): raise ValueError("Absolute paths required")
        if not cfg.get("asset_roots") or any(not Path(x).is_absolute() for x in cfg["asset_roots"]): raise ValueError("Absolute asset roots required")
        roots=[Path(x).resolve() for x in cfg["asset_roots"]]
        for path in (cfg["model"],cfg["fonts"],cfg["data_root"]):
            if not any(Path(path).resolve().is_relative_to(root) for root in roots): raise ValueError("Asset path outside scanned roots")
        self.w=Path(cfg["work_dir"]); self.fp=self.w/"fingerprint.json"; self.reg=self.w/"registration.json"; self.decision=self.w/"batch-decision.json"
    def ensure_migration(self,c_registration_hash):
        from stage import validate_receipt, digest
        from c_migration_check import check_registration
        check_registration(self.c['c_registration'],c_registration_hash)
        out=Path(self.c['c_migration']); receipt=self.w/'stages'/'c-migration.receipt.json'
        if not out.exists():
            args=cmd('c_migration_check.py',*self.base(),'--weights',self.c['c_weights'],'--train-receipt',self.c['c_train_receipt'],'--fingerprint',self.fp,'--provenance',self.c['c_provenance'],'--c-registration',self.c['c_registration'],'--c-registration-sha256',c_registration_hash,'--original-val',self.c['c_original_val'],'--out',out)
            rc,_=self.stage('migration','c-migration',args,[out])
            if rc: raise RuntimeError('C migration replay failed')
        item=validate_receipt(receipt)
        if item['stage']!='migration' or not any(Path(x['path']).resolve()==out.resolve() and x['sha256']==digest(out) for x in item['outputs']): raise ValueError('C migration receipt mismatch')
        return digest(out)

    def run(self, registration_hash, decision_hash, migration_hash, c_registration_hash):
        from asset_admission import validate_main
        validate_main(self.reg,registration_hash); approved(self.decision,decision_hash)
        approved(self.c['c_registration'],c_registration_hash)
        actual_migration_hash=self.ensure_migration(c_registration_hash)
        if migration_hash is not None and actual_migration_hash!=migration_hash: raise ValueError('Migration hash mismatch')
        from c_migration_check import check_registration
        c_reg,_=check_registration(self.c['c_registration'],c_registration_hash); migration=load(self.c['c_migration'])
        if c_reg.get('status')!='pass' or migration.get('status')!='pass' or migration.get('c_registration_sha256')!=c_registration_hash or migration.get('candidate_fingerprint_sha256')!=__import__('stage').digest(self.fp) or migration.get('first_count')!=16 or migration.get('tail_count')!=8: raise ValueError('C independent registration or migration replay missing')
        reg=load(self.reg)
        if reg.get("package_sha256") != __import__("stage").digest(Path(__file__).with_name("package-manifest.json")): raise ValueError("Registration package mismatch")
        if load(self.decision).get("batch_star")!=16: raise ValueError("T/N require direct batch 16")
        for arm in ("T","N"):
            for seed in SEEDS:
                label=f"{arm.lower()}-{seed}"; train=self.w/(label+"-train"); val=self.w/(label+"-val"); replay=self.w/(label+"-replay.json"); cal=self.w/(label+"-calibration.json"); weight=train/"weights.pt"; run_id=f"typo-defense-{arm.lower()}-v01"
                rc,tr=self.stage("train",label+"-train",cmd("train.py","--arm",arm,"--seed",seed,"--steps",1250,*self.base(),"--out",train),[weight,train/"train-log.jsonl"])
                if rc: raise RuntimeError("Training failed")
                common=[*self.base(),"--arm",arm,"--run-id",run_id,"--weights",weight,"--seed",seed,"--batch-size",16,"--train-receipt",tr,"--registration",self.reg,"--decision",self.decision,"--fingerprint",self.fp]
                rc,sr=self.stage("score",label+"-val",cmd("score.py",*common,"--formal-val","--out",val),[val/"scores.csv",val/"sidecar.json",val/"metadata.json"],[tr])
                if rc: raise RuntimeError("Scoring failed")
                rc,rr=self.stage("replay",label+"-replay",cmd("replay.py",*common,"--formal-dir",val,"--out",replay),[replay],[tr,sr])
                if rc: raise RuntimeError("Replay failed")
                rc,_=self.stage("calibration",label+"-calibration",cmd("calibrate.py","--arm",arm,"--seed",seed,"--run-id",run_id,"--val",val,"--replay",replay,"--train-receipt",tr,"--score-receipt",sr,"--replay-receipt",rr,"--out",cal),[cal],[tr,sr,rr])
                if rc: raise RuntimeError("Calibration failed")

def main():
    p=argparse.ArgumentParser(); p.add_argument("config"); p.add_argument("--registration-sha256",required=True); p.add_argument("--decision-sha256",required=True); p.add_argument("--migration-sha256"); p.add_argument("--c-registration-sha256",required=True); a=p.parse_args()
    if os.environ.get("GPU_WORKFLOW_LOCKED")!="1": raise ValueError("Use exclusive flock")
    TNWorkflow(load(a.config)).run(a.registration_sha256,a.decision_sha256,a.migration_sha256,a.c_registration_sha256)
if __name__=="__main__": main()
