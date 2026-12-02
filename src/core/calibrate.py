"""Calibrate a complete replayed T/N clean validation run."""
import argparse, math
from pathlib import Path
from metrics import select_threshold, metrics
from score_helpers import fixed_ids, load_json, sha, validate_formal_csv, write_json_new
from stage import validate_receipt

def calibrate(arm, seed, run_id, val, replay, train_receipt, score_receipt, replay_receipt, out):
    if arm not in ("T", "N"): raise ValueError("T/N only")
    val=Path(val); side=load_json(val/"sidecar.json"); rep=load_json(replay)
    for r, stage in ((train_receipt, 'train'), (score_receipt, 'score'), (replay_receipt, 'replay')):
        if validate_receipt(r).get('stage') != stage: raise ValueError('Receipt stage mismatch')
    csv=val/"scores.csv"; h=sha(csv)
    expected={"arm":arm,"seed":seed,"run_id":run_id,"purpose":"formal-val","rows":1000,"batch_size":16,"batch_star":16,"steps":1250,"scores_sha256":h,"prediction_sha256":h,"training_receipt_sha256":sha(train_receipt)}
    if any(side.get(k)!=v for k,v in expected.items()): raise ValueError("Sidecar mismatch")
    for k,v in {"status":"pass","arm":arm,"seed":seed,"run_id":run_id,"batch_size":16,"scores_sha256":h,"sidecar_sha256":sha(val/"sidecar.json"),"training_receipt_sha256":sha(train_receipt),"first_count":16,"tail_count":8,"weights_sha256":side["weights_sha256"],"stable_fingerprint_sha256":side["stable_fingerprint_sha256"],"package_sha256":side["package_sha256"]}.items():
        if rep.get(k)!=v: raise ValueError("Replay mismatch")
    def bound(receipt,path):
        target=Path(path).resolve()
        if not any(Path(x["path"]).resolve()==target and x["sha256"]==sha(target) for x in load_json(receipt)["outputs"]): raise ValueError("Receipt does not bind artifact")
    if not any(x["sha256"] == side["weights_sha256"] for x in load_json(train_receipt)["outputs"]): raise ValueError("Training receipt does not bind scored weights")
    for r,x in ((score_receipt,csv),(score_receipt,val/"sidecar.json"),(replay_receipt,replay)): bound(r,x)
    rows=validate_formal_csv(csv,fixed_ids(),seed,16,run_id,arm)
    labels=[int(x["label"]) for x in rows]; scores=[float(x["score"]) for x in rows]
    threshold=select_threshold(labels,scores)
    write_json_new(out,{"arm":arm,"seed":seed,"threshold":threshold if math.isfinite(threshold) else ("+inf" if threshold>0 else "-inf"),"rule":"score > threshold; midpoint or infinity; ties abs then smaller", "metrics":metrics(labels,scores,threshold),"scores_sha256":h,"sidecar_sha256":sha(val/"sidecar.json"),"replay_sha256":sha(replay),"train_receipt_sha256":sha(train_receipt),"score_receipt_sha256":sha(score_receipt),"replay_receipt_sha256":sha(replay_receipt),"stable_fingerprint_sha256":side["stable_fingerprint_sha256"],"package_sha256":side["package_sha256"]})

def main():
    p=argparse.ArgumentParser(); p.add_argument("--arm",required=True,choices=("T","N")); p.add_argument("--seed",required=True,type=int); p.add_argument("--run-id",required=True)
    for n in ("val","replay","train-receipt","score-receipt","replay-receipt","out"): p.add_argument("--"+n,required=True)
    a=p.parse_args(); calibrate(a.arm,a.seed,a.run_id,a.val,a.replay,a.train_receipt,a.score_receipt,a.replay_receipt,a.out)
if __name__=="__main__": main()
