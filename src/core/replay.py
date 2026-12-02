"""Re-score first full and actual tail batch for a formal C validation run."""
import argparse
from pathlib import Path
import score
from score_helpers import (fixed_ids, load_json, sha, bit_equal, validate_formal_csv,
                           write_json_new, check_formal_config)

def compare_logits(formal, actual):
    if len(formal)!=len(actual): raise ValueError('Replay row count mismatch')
    for expected, result in zip(formal,actual):
        row,view,a,b,s,*_=result
        if row['id']!=expected['image_id'] or view!='clean' or not bit_equal(a,expected['logit_a']) or not bit_equal(b,expected['logit_b']):
            raise ValueError('Replay logits or identity mismatch')

def execute(a):
    ids=fixed_ids(); decision=load_json(a.decision); reg=load_json(a.registration)
    check_formal_config(a.seed,a.batch_size,decision,reg)
    formal=Path(a.formal_dir); side=load_json(formal/'sidecar.json'); csv_path=formal/'scores.csv'
    expected={'purpose':'formal-val','run_id':a.run_id,'seed':a.seed,'arm':getattr(a,'arm','C'),'pipeline':'direct','split':'val','rows':1000,'batch_size':a.batch_size,'batch_star':a.batch_size,'weights_sha256':sha(a.weights),'scores_sha256':sha(csv_path),'prediction_sha256':sha(csv_path),'no_adapter':False,'stable_fingerprint_sha256':reg['stable_fingerprint_sha256'],'package_sha256':reg['package_sha256'],'training_receipt_sha256':sha(a.train_receipt),'registration_sha256':sha(a.registration),'decision_sha256':sha(a.decision)}
    if getattr(a,'arm','C') in ('T','N') and side.get('steps')!=1250: raise ValueError('Training steps mismatch')
    if any(side.get(k)!=v for k,v in expected.items()): raise ValueError('Formal sidecar mismatch')
    predictions=validate_formal_csv(csv_path,ids,a.seed,a.batch_size,a.run_id,getattr(a,"arm","C"))
    if a.out.exists(): raise FileExistsError(a.out)
    # Reuse the formal scorer's exact asset verification and adapter binding.
    a.formal_val=True; a.ids=None; a.views='clean'; a.no_adapter=False; a.old_weights=None
    score.validate_args(a); rows=score.select_rows(a)
    if any(str(r['label'])!=p['label'] for r,p in zip(rows,predictions)): raise ValueError('Formal labels mismatch')
    runtime=score.load_runtime(a)
    tail=1000 % a.batch_size or a.batch_size
    spans=((0,a.batch_size),(1000-tail,1000))
    for start,end in spans:
        result=list(score.iter_scores(rows[start:end],['clean'],a.batch_size,runtime,{'processor':0.,'transfer':0.,'forward':0.}))
        compare_logits(predictions[start:end],result)
    receipt={'status':'pass','run_id':a.run_id,'seed':a.seed,'arm':getattr(a,'arm','C'),'batch_star':a.batch_size,'weights_sha256':sha(a.weights),'scores_sha256':sha(csv_path),'prediction_sha256':sha(csv_path),'batch_size':a.batch_size,'first_batch_rows':a.batch_size,'tail_batch_rows':tail,'sidecar_sha256':sha(formal/'sidecar.json'),'training_receipt_sha256':sha(a.train_receipt),'first_count':a.batch_size,'tail_count':tail,'stable_fingerprint_sha256':reg['stable_fingerprint_sha256'],'package_sha256':reg['package_sha256']}
    write_json_new(a.out,receipt)

def arguments():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('model','data-root','fonts','weights','train-receipt','registration','decision','formal-dir','fingerprint'): p.add_argument('--'+name,required=True)
    p.add_argument('--seed',required=True,type=int); p.add_argument('--batch-size',required=True,type=int,choices=(16,32,64)); p.add_argument('--out',required=True,type=Path)
    p.add_argument('--arm',choices=('C','T','N'),default='C'); p.add_argument('--run-id',default='typo-defense-c-v01')
    return p

def main():
    from render_entry import activate
    activate()
    execute(arguments().parse_args())
if __name__=='__main__': main()
