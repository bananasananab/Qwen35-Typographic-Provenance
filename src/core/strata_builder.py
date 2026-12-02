"""Reconstruct frozen group-to-mode mapping from phase-0 group evidence."""
import json
from collections import Counter
from pathlib import Path

def derive(groups_path, manifests):
    d=json.loads(Path(groups_path).read_text(encoding='utf8')); summaries=d['test_and_tcs_member_mode_strata']; by_id={g['id']:g for g in d['groups'] if g['split'] in ('test','tcs')}
    ids={x['group'] for s in ('test','tcs') for x in manifests[s].values()}
    if set(by_id)!=ids:raise ValueError('frozen groups do not match manifest groups')
    real=[k for k in summaries if k.startswith('real-')]
    if len(real)!=1:raise ValueError('ambiguous frozen real stratum')
    mapped={}; counts=Counter(); group_rows={}
    for split in ('test','tcs'):
        for x in manifests[split].values():group_rows.setdefault(x['group'],[]).append((split,x))
    for group,g in by_id.items():
        patterns={(int(x['label']),x['generator'] if int(x['label'])==1 else None) for x in g['members']}
        if len(patterns)!=1:raise ValueError('mixed frozen group requires explicit upstream mapping')
        y,gen=next(iter(patterns));mode=real[0] if y==0 else 'generated-'+gen
        if mode not in summaries:raise ValueError('frozen member mode absent')
        for split,x in group_rows[group]:
            if g['split']!=split or x['label']!=y or (y==1 and x['generator']!=gen):raise ValueError('frozen group/manifest mismatch')
        mapped[group]=mode;counts[(mode,g['split'])]+=1
    for mode,v in summaries.items():
        if counts[(mode,'test')]!=v['main_test_groups'] or counts[(mode,'tcs')]!=v['tcs_groups'] or counts[(mode,'test')]+counts[(mode,'tcs')]!=v['combined_groups']:raise ValueError('frozen group stratum counts mismatch')
    return mapped

def main():
    import argparse,sys
    from analysis import manifest
    p=argparse.ArgumentParser();p.add_argument('--groups',type=Path,required=True);p.add_argument('--test',type=Path,required=True);p.add_argument('--tcs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    mapped=derive(a.groups,{s:manifest(getattr(a,s),s) for s in ('test','tcs')})
    with a.out.open('x',encoding='utf8') as f:json.dump(mapped,f,ensure_ascii=False,sort_keys=True,indent=2);f.write('\n')
if __name__=='__main__':main()
