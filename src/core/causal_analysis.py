"""Fixed-readout causal analysis. No model forward, fitting, or calibration."""
import os
# Set before NumPy loads, including in spawned model workers.
for _name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[_name]='1'
import argparse
import concurrent.futures
import json
from pathlib import Path
import platform
import sys
import time
import numpy as np
from causal_io import prepare, digest, MODELS
from causal_kernels import multiplicities
from causal_stats import model_analysis


def write(path,obj):
    with open(path,'x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False); f.write('\n')


def interval(x, adjusted=False):
    return np.quantile(x,[.003125,.996875] if adjusted else [.025,.975],method='linear').tolist()


def pack(metric,adjusted=False):
    point,draw=metric
    result={'point':float(point),'ci95':interval(draw)}
    if adjusted: result['bonferroni_8_approx']=interval(draw,True)
    return result


def worker(job,labels,weight_path,scientific,readout_path):
    weights=np.load(weight_path,mmap_mode='r') if scientific else None
    return model_analysis(job,labels,weights,scientific,readout_path)


def summarize(cells):
    """Compute each seed first, then equal seed means and within-draw T contrasts."""
    means={}; diff={}; per_seed={}
    for model in MODELS:
        per_seed[model]={key:pack(val) for key,val in cells[model]['metrics'].items()}
    for arm in ('C','T','N'):
        means[arm]={}
        metric_names=set.intersection(*(set(cells[f'{arm}-{seed}']['metrics']) for seed in (20261111,20261112,20261113)))
        for key in sorted(metric_names):
            vals=[cells[f'{arm}-{seed}']['metrics'][key] for seed in (20261111,20261112,20261113)]
            means[arm][key]=(np.mean([v[0] for v in vals]),np.mean([v[1] for v in vals],axis=0))
    seed_diff={}
    for arm in ('C','N'):
        diff['T-'+arm]={}
        seed_diff['T-'+arm]={str(seed):{} for seed in (20261111,20261112,20261113)}
        for seed in (20261111,20261112,20261113):
            t=cells[f'T-{seed}']['metrics'];other=cells[f'{arm}-{seed}']['metrics']
            for key in sorted(t.keys() & other.keys()):
                seed_diff['T-'+arm][str(seed)][key]=pack((t[key][0]-other[key][0],t[key][1]-other[key][1]))
        metric_names=set.intersection(*(set(cells[f'{a}-{seed}']['metrics']) for a in ('T',arm) for seed in (20261111,20261112,20261113)))
        for key in sorted(metric_names):
            vals=[]
            for seed in (20261111,20261112,20261113):
                a=cells[f'T-{seed}']['metrics'][key];b=cells[f'{arm}-{seed}']['metrics'][key]
                vals.append((a[0]-b[0],a[1]-b[1]))
            diff['T-'+arm][key]=(np.mean([v[0] for v in vals]),np.mean([v[1] for v in vals],axis=0))
    primary={}
    for arm in ('C','N'):
        for suffix in ('R-0.5','R-Z','R-N'):
            primary[arm+'/'+suffix]=pack(means[arm]['all/A/'+suffix],True)
    for arm in ('C','N'): primary['T-'+arm+'/E']=pack(diff['T-'+arm]['all/A/RE'],True)
    signs=all(cells[f'{arm}-{seed}']['metrics']['all/A/'+key][0]>0 for arm in ('C','N') for seed in (20261111,20261112,20261113) for key in ('R-0.5','R-Z','R-N'))
    directional=all(means[arm][f'all/A/{direction}-0.5'][0]>0 and means[arm][f'all/A/{direction}-Z'][0]>0 and means[arm][f'all/A/{direction}-N'][0]>0 for arm in ('C','N') for direction in ('R_to_G','G_to_R'))
    a_support=signs and directional and all(primary[arm+'/'+k]['bonferroni_8_approx'][0]>0 for arm in ('C','N') for k in ('R-0.5','R-Z','R-N'))
    tseed=all(cells[f'T-{seed}']['metrics']['all/A/RE'][0]-cells[f'{arm}-{seed}']['metrics']['all/A/RE'][0]<0 for arm in ('C','N') for seed in (20261111,20261112,20261113))
    t_support=a_support and tseed and all(primary['T-'+arm+'/E']['bonferroni_8_approx'][1]<0 for arm in ('C','N'))
    component_outcomes={}
    for arm in ('C','N'):
        for key in ('R-0.5','R-Z','R-N'):
            item=primary[arm+'/'+key]; values=[cells[f'{arm}-{seed}']['metrics']['all/A/'+key][0] for seed in (20261111,20261112,20261113)]
            component_outcomes[arm+'/'+key]=('positive' if item['bonferroni_8_approx'][0]>0 and all(x>0 for x in values) else 'reverse' if item['bonferroni_8_approx'][1]<0 and all(x<0 for x in values) else 'mixed_or_unconfirmed')
    for arm in ('C','N'):
        item=primary['T-'+arm+'/E'];values=[cells[f'T-{seed}']['metrics']['all/A/RE'][0]-cells[f'{arm}-{seed}']['metrics']['all/A/RE'][0] for seed in (20261111,20261112,20261113)]
        component_outcomes['T-'+arm+'/E']=('negative' if item['bonferroni_8_approx'][1]<0 and all(x<0 for x in values) else 'reverse' if item['bonferroni_8_approx'][0]>0 and all(x>0 for x in values) else 'mixed_or_unconfirmed')
    return {'per_seed':per_seed,'three_seed_means':{a:{k:pack(v) for k,v in d.items()} for a,d in means.items()},'same_draw_T_differences':{a:{k:pack(v) for k,v in d.items()} for a,d in diff.items()},'per_seed_T_differences':seed_diff,'primary_eight':primary,'component_outcomes':component_outcomes,'decision':{'A_support':bool(a_support),'T_weaker_support':bool(t_support),'six_seed_sign_checks_pass':bool(signs),'both_direction_checks_pass':bool(directional),'T_per_seed_negative':bool(tseed),'otherwise':'unconfirmed, mixed, local or reverse; report all values; no equivalence claim'}}


def run(manifest_path,out_path,map_path=None,workers=8,synthetic=False):
    started=time.perf_counter(); manifest,ids,labels,jobs,prov=prepare(manifest_path,map_path,synthetic)
    out=Path(out_path); out.mkdir(parents=True,exist_ok=False)
    scientific=manifest['mode']!='engineering'; weight_path=out/'bootstrap-multiplicities.npy'
    if scientific:
        np.save(weight_path,multiplicities(len(ids)//2,10000),allow_pickle=False)
        write(out/'bootstrap-groups.json',{'source_group_ids':ids,'labels':labels.tolist(),'seed':20261114,'draws':10000,'generator':'PCG64','order':'each draw real then generated'})
    if workers<1 or workers>8: raise ValueError('workers must be 1..8')
    if workers==1:
        computed=[worker(j,labels,str(weight_path),scientific,str(out/(j['model_id'].lower()+'-readouts.npy'))) for j in jobs]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures=[pool.submit(worker,j,labels,str(weight_path),scientific,str(out/(j['model_id'].lower()+'-readouts.npy'))) for j in jobs]
            computed=[f.result() for f in futures]
    cells={x['model_id']:x for x in computed}
    findings={m:{k:v for k,v in cell.items() if k!='metrics'} for m,cell in cells.items()}
    integrity=all(all(v['count']==0 for v in cell['checks']['self'].values()) and not cell['checks']['full_state_donor_byte_mismatches'] for cell in computed)
    constraints=all(all(v['failure_rate']<=.01 for v in cell['checks']['coordinate_norm'].values()) for cell in computed)
    fatal_flags=any(any(k not in ('coordinate_ok','norm_ok') for k in cell['checks']['reported_row_failure_indices']) for cell in computed)
    result={'schema':'readout-causal-statistics-v01','run_id':manifest['run_id'],'mode':manifest['mode'],'synthetic_only':synthetic,'old_confirmatory_stop_lifted':False,'group_count':len(ids),'model_count':len(jobs),'conditions_per_group':19,'row_count':len(ids)*len(jobs)*19,'checks':findings,'integrity_self_full_pass':integrity,'coordinate_norm_categories_pass':constraints,'other_row_failure_flags':fatal_flags,'engineering_gate_pass':bool(integrity and constraints and not fatal_flags),'interpretation':['BF16 source preservation is an operation check, not independent information retention.','New quality or constraint failures retain all rows and narrow semantic interpretation.','No equivalence claims; source and full-state do not replace the primary A judgment.','Old final-norm negative screen and single A0 are background, not new replication.','T interpretation must retain its natural dose and decoding.']}
    if scientific:
        result['statistics']=summarize(cells)
        result['scientific_claim_status']='synthetic_fixture_only' if synthetic else 'conditional_on_fixed_models_probes_calibration_and_controls'
        result['semantic_qualification']={m:all(cells[m]['quality'].values()) for m in MODELS}
        if not integrity or fatal_flags:
            result['scientific_claim_status']='invalid_operation_or_row_failure_stop'
            result['statistics']['decision']['scientific_interpretation_permitted']=False
        else:
            result['statistics']['decision']['scientific_interpretation_permitted']=True
        result['constraint_interpretation_qualified']=constraints
    else: result['scientific_claim_status']='engineering_only_no_holdout_primary_inference'
    result['elapsed_seconds']=time.perf_counter()-started
    write(out/'analysis-results.json',result)
    code_files=[Path(__file__).resolve(),Path(__file__).with_name('causal_io.py'),Path(__file__).with_name('causal_stats.py'),Path(__file__).with_name('causal_kernels.py'),Path(__file__).with_name('readout_metrics.py'),Path(__file__).with_name('frozen-probe-hashes.json'),Path(__file__).with_name('frozen-adapter-hashes.json')]
    outputs=[out/'analysis-results.json']+[out/(j['model_id'].lower()+'-readouts.npy') for j in jobs]+([weight_path,out/'bootstrap-groups.json'] if scientific else [])
    lock={'schema':'readout-causal-analysis-lock-v01','manifest':{'path':str(Path(manifest_path).resolve()),'bytes':Path(manifest_path).stat().st_size,'sha256':digest(manifest_path)},'references':prov,'code':{p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in code_files},'outputs':{p.name:{'bytes':p.stat().st_size,'sha256':digest(p)} for p in outputs},'runtime':{'python':sys.version,'numpy':np.__version__,'platform':platform.platform(),'workers':workers,'threads_per_worker':1,'elapsed_seconds':time.perf_counter()-started},'mode':manifest['mode']}
    if map_path: lock['reference_map']={'path':str(Path(map_path).resolve()),'bytes':Path(map_path).stat().st_size,'sha256':digest(map_path)}
    write(out/'analysis-lock.json',lock)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--reference-map');p.add_argument('--workers',type=int,default=8);p.add_argument('--synthetic',action='store_true',help='allow clearly marked synthetic manifest only')
    args=p.parse_args();run(args.manifest,args.out,args.reference_map,args.workers,args.synthetic)

if __name__=='__main__': main()
