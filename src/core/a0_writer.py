"""The frozen auxiliary writer with its run identity supplied by the bridge."""
import csv
from pathlib import Path
import math
from aux_common import FIELDS, finite_score

def score_items(items, scorer, out, run_id, threshold=-1.4375):
    seen=set(); total=0; pending=[]; batch=16
    if not run_id or run_id=='typo-defense-v01' or threshold != -1.4375:
        raise ValueError('Invalid exploratory run or threshold')
    with Path(out).open('x',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader()
        def flush():
            nonlocal total
            if not pending:return
            values=scorer([x[2] for x in pending])
            if len(values)!=len(pending):raise ValueError('Score count mismatch')
            for pos,((row,view,_),(a,b,s)) in enumerate(zip(pending,values)):
                if not finite_score(a,b,s):raise ValueError('Nonfinite or inconsistent score')
                w.writerow(dict(run_id=run_id,arm='A0',seed=0,pipeline='A0',split='test',image_id=row['id'],label=row['label'],view=view,logit_a=a,logit_b=b,score=s,status='ok',batch_index=total//batch,batch_len=len(pending),position=pos,description_failed='',description='',source_group_id=row.get('source_group_id',''),generator=row.get('generator',''),tau=threshold,pred=int(float(s)>float(threshold))))
                total+=1
            pending.clear()
        for row,view,image in items:
            key=(row['id'],view)
            if key in seen:raise ValueError('Duplicate identity/view')
            seen.add(key);pending.append((row,view,image))
            if len(pending)==batch:flush()
        flush()
    return total
