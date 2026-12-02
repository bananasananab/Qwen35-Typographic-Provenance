import csv, json, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import calibrate, replay, score_helpers as h
from metrics import select_threshold
from workflow import SEEDS

class Tests(unittest.TestCase):
 def test_weight_binding(self):
  with tempfile.TemporaryDirectory() as d:
   w=Path(d)/"weights"; w.write_bytes(b"x"); digest=h.sha(w)
   receipt={"status":"ok","stage":"train","exit_code":0,"outputs":[{"path":str(w),"sha256":digest}]}
   for arm in ("T","N"):
    for seed in SEEDS:
     h.check_weight({"arm":arm,"seed":seed,"steps":1250},seed,digest,receipt,w,arm)
     for bad in ({"arm":arm,"seed":seed,"steps":30},{"arm":arm,"seed":seed,"steps":1250,"step":1250},{"arm":"C","seed":seed,"steps":1250}):
      with self.assertRaises(ValueError): h.check_weight(bad,seed,digest,receipt,w,arm)
 def test_threshold_and_float(self):
  self.assertEqual(select_threshold([0,1],[0.,2.]),1.)
  self.assertFalse(h.bit_equal(0.,-0.)); self.assertFalse(h.finite_score(0,1,float("nan")))
  self.assertEqual(select_threshold([0,1],[1.,1.]),float("-inf"))
 def test_replay(self):
  p=[{"image_id":"a","logit_a":"1.0","logit_b":"2.0"}]
  replay.compare_logits(p,[({"id":"a"},"clean",1.,2.,1.)])
  with self.assertRaises(ValueError): replay.compare_logits(p,[({"id":"a"},"clean",1.,2.1,1.1)])

 def test_workflow_six_runs(self):
  import tn_workflow
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); package_hash=h.sha(Path(tn_workflow.__file__).with_name("package-manifest.json"))
   (root/"registration.json").write_text(json.dumps({"package_sha256":package_hash,"stable_fingerprint_sha256":"a"*64}))
   (root/"batch-decision.json").write_text(json.dumps({"batch_star":16}))
   (root/"fingerprint.json").write_text('{}'); (root/'c-reg').write_text(json.dumps({'status':'pass'})); (root/'migration').write_text(json.dumps({'status':'pass','c_registration_sha256':'c','candidate_fingerprint_sha256':h.sha(root/'fingerprint.json'),'first_count':16,'tail_count':8}))
   w=tn_workflow.TNWorkflow({"model":d,"fonts":d,"data_root":d,"work_dir":d,"asset_roots":[d],"c_registration":str(root/"c-reg"),"c_migration":str(root/"migration")}); calls=[]
   def stage(name,label,args,outputs,prereqs=()): calls.append((name,label,args)); return 0,root/(label+".receipt")
   w.stage=stage
   with patch("tn_workflow.approved"),patch("asset_admission.validate_main"),patch("c_migration_check.check_registration",return_value=({"status":"pass"},{})),patch.object(w,"ensure_migration",return_value="m"): w.run("x","y","m","c")
   self.assertEqual(len(calls),24)
   for arm in ("T","N"):
    for seed in SEEDS:
     c=next(x for x in calls if x[1]==f"{arm.lower()}-{seed}-train")
     self.assertEqual(c[2][c[2].index("--arm")+1],arm); self.assertEqual(c[2][c[2].index("--steps")+1],"1250")

 def test_complete_calibration_and_partial(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d); val=p/"val"; val.mkdir(); ids=[str(i) for i in range(1000)]; csvpath=val/"scores.csv"
   with csvpath.open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=h.FORMAL_FIELDS); w.writeheader()
    for i in range(1000): w.writerow(dict(run_id="run",arm="T",seed=SEEDS[0],pipeline="direct",split="val",image_id=ids[i],label=i%2,view="clean",logit_a=0,logit_b=i%2,score=i%2,status="ok",batch_index=i//16,batch_len=min(16,1000-i//16*16),position=i%16))
   def receipt(name,stage,paths):
    f=p/name; f.write_text(json.dumps({"status":"ok","exit_code":0,"stage":stage,"outputs":[{"path":str(x),"sha256":h.sha(x)} for x in paths]})); return f
   weight=p/"weight"; weight.write_text("weight"); tr=receipt("train","train",[weight]); digest=h.sha(csvpath)
   side={"arm":"T","seed":SEEDS[0],"run_id":"run","purpose":"formal-val","rows":1000,"batch_size":16,"batch_star":16,"steps":1250,"scores_sha256":digest,"prediction_sha256":digest,"training_receipt_sha256":h.sha(tr),"stable_fingerprint_sha256":"a"*64,"package_sha256":"b"*64,"weights_sha256":h.sha(weight)}
   (val/"sidecar.json").write_text(json.dumps(side)); sr=receipt("score","score",[csvpath,val/"sidecar.json"])
   rep=p/"replay"; rep.write_text(json.dumps({"status":"pass","arm":"T","seed":SEEDS[0],"run_id":"run","batch_size":16,"scores_sha256":digest,"sidecar_sha256":h.sha(val/"sidecar.json"),"training_receipt_sha256":h.sha(tr),"first_count":16,"tail_count":8,"weights_sha256":h.sha(weight),"stable_fingerprint_sha256":"a"*64,"package_sha256":"b"*64})); rr=receipt("rr","replay",[rep]); out=p/"cal"
   with patch("calibrate.fixed_ids",return_value=ids): calibrate.calibrate("T",SEEDS[0],"run",val,rep,tr,sr,rr,out)
   self.assertEqual(json.loads(out.read_text())["threshold"],0.5)
   with csvpath.open("a") as f: f.write("partial")
   with self.assertRaises(ValueError): calibrate.calibrate("T",SEEDS[0],"run",val,rep,tr,sr,rr,p/"cal2")
 def test_calibration_partial_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises((ValueError,FileNotFoundError)): calibrate.calibrate("T",SEEDS[0],"x",d,Path(d)/"r",Path(d)/"t",Path(d)/"s",Path(d)/"rr",Path(d)/"out")
