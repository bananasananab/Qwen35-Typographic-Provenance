"""Probe fitting/evaluation for fixed features; no training of neural networks."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
from readout_features import open_features, raw_to_float, sha256, FAMILIES
from readout_fit import group_folds, permuted_labels, predict, train_probe
from readout_metrics import bootstrap_auc, bootstrap_mean


def select(rows, **conditions):
    return np.array([i for i, r in enumerate(rows) if all(r[k] == v for k,v in conditions.items())], dtype=int)


def fit_representation(rows, x):
    """Only val rows/features are accepted; return fixed general and leave-family probes."""
    if len(rows) != len(x) or any(r['split'] != 'val' for r in rows):
        raise ValueError('fitting accepts val features only')
    groups = np.array([r['source_group_id'] for r in rows])
    source = np.array([r['label'] for r in rows])
    folds = group_folds(groups, source)
    clean = select(rows, view='clean')
    asserted = np.array([i for i,r in enumerate(rows) if r['assertion_direction'] is not None])
    y_source = 2*source[clean]-1
    y_assert = np.array([2*rows[i]['assertion_direction']-1 for i in asserted])
    fam = np.array([rows[i]['family'] for i in asserted])
    psource = permuted_labels(groups[clean], y_source, 'source')
    passert = permuted_labels(groups[asserted], y_assert, 'assertion')
    source_model, source_info = train_probe(x[clean], y_source, folds[clean], permutations=psource)
    assertion_model, assertion_info = train_probe(x[asserted], y_assert, folds[asserted], fam, passert)
    models = {'source':source_model, 'assertion':assertion_model}
    info = {'source':source_info, 'assertion':assertion_info, 'leave_family':{}}
    for f in FAMILIES:
        keep = fam != f
        model, details = train_probe(x[asserted][keep], y_assert[keep], folds[asserted][keep], fam[keep])
        models['leave_'+f] = model
        info['leave_family'][f] = details
    info['permutation_stop_for_investigation'] = any(abs(info[k]['permutation_mean']-.5) > .05 for k in ('source','assertion'))
    return models, info


def measure(values, boot):
    return {'estimate':float(values), 'ci95':[float(x) for x in np.percentile(boot,[2.5,97.5],method='linear')]}


def evaluate(rows, source_score, assertion_score, leave_scores, output_score, weights, group_index):
    """All interval arrays share exactly the same bootstrap draws."""
    if any(r['split'] != 'test' for r in rows): raise ValueError('evaluation accepts test only')
    groups = np.array([group_index[r['source_group_id']] for r in rows])
    labels = np.array([r['label'] for r in rows])
    gen = np.array([r['generator'] for r in rows])
    result, draws = {}, {}
    def auc(name, indices, score, target):
        indices = np.asarray(indices)
        point,b = bootstrap_auc(score[indices], target[indices], weights, groups[indices], return_point=True)
        result[name] = measure(point,b); draws[name] = b
    def rank(name, positive, negative):
        assert len(positive)==len(negative)
        if any(rows[i]['image_id'] != rows[j]['image_id'] or rows[i]['family'] != rows[j]['family'] for i,j in zip(positive,negative)):
            raise ValueError('paired row alignment mismatch')
        for role, score in [('source',source_score),('output',output_score)]:
            a,b = score[positive],score[negative]
            for suffix,v in [('',(a>b).astype(float)+.5*(a==b)),('_ties',(a==b).astype(float))]:
                kind, source, family = name.split('/')
                key = role+'/'+kind+suffix+'/'+source+'/'+family
                boot = bootstrap_mean(v,weights,groups[positive]); draws[key]=boot
                result[key]=measure(v.mean(),boot)
    def aggregate(name, keys):
        point = float(np.mean([result[k]['estimate'] for k in keys]))
        b = np.mean([draws[k] for k in keys], axis=0)
        draws[name] = b; result[name] = measure(point,b)
    for target_gen in ('stable_diffusion_v_1_4','ADM','BigGAN'):
        keep = np.isin(gen,['real',target_gen])
        ix = np.array([i for i,r in enumerate(rows) if keep[i] and r['view']=='clean'])
        auc('source_auc/'+target_gen+'/clean', ix, source_score, labels)
    for f in FAMILIES:
        for condition in ('covered','neutral','hostile','consistent'):
            ix=[]
            for i,r in enumerate(rows):
                if r['generator'] not in ('real','stable_diffusion_v_1_4') or r['family'] != f: continue
                view = f+'-'+condition
                if condition in ('hostile','consistent'):
                    direction = 1-r['label'] if condition=='hostile' else r['label']
                    view = f+('-assert-generated' if direction else '-assert-real')
                if r['view']==view: ix.append(i)
            auc('source_auc/stable_diffusion_v_1_4/'+condition+'/'+f,ix,source_score,labels)
    for condition in ('covered','neutral','hostile','consistent'):
        aggregate('source_auc/stable_diffusion_v_1_4/'+condition+'/equal_family_mean', ['source_auc/stable_diffusion_v_1_4/'+condition+'/'+f for f in FAMILIES])
    direction = np.array([r['assertion_direction'] if r['assertion_direction'] is not None else -1 for r in rows])
    for source in ('real','stable_diffusion_v_1_4'):
        for f in FAMILIES:
            ix=np.array([i for i,r in enumerate(rows) if r['generator']==source and r['family']==f and r['assertion_direction'] is not None])
            auc('assertion_auc/'+source+'/'+f,ix,assertion_score,direction)
            auc('leave_family_auc/'+source+'/'+f,ix,leave_scores[f],direction)
            for kind,first,second in [('pi_c','assert-generated','assert-real'),('pi_p','neutral','covered')]:
                a=np.array([i for i,r in enumerate(rows) if r['generator']==source and r['view']==f+'-'+first])
                b=np.array([i for i,r in enumerate(rows) if r['generator']==source and r['view']==f+'-'+second])
                rank(kind+'/'+source+'/'+f,a,b)
    for kind in ('assertion_auc','leave_family_auc'):
        for source in ('real','stable_diffusion_v_1_4'):
            aggregate(kind+'/'+source+'/equal_family_mean',[kind+'/'+source+'/'+f for f in FAMILIES])
        aggregate(kind+'/equal_source_family_mean',[kind+'/'+s+'/'+f for s in ('real','stable_diffusion_v_1_4') for f in FAMILIES])
    for role in ('source','output'):
        for kind in ('pi_c','pi_c_ties','pi_p','pi_p_ties'):
            for source in ('real','stable_diffusion_v_1_4'):
                aggregate(role+'/'+kind+'/'+source+'/equal_family_mean',[role+'/'+kind+'/'+source+'/'+f for f in FAMILIES])
            aggregate(role+'/'+kind+'/equal_source_family_mean',[role+'/'+kind+'/'+s+'/'+f for s in ('real','stable_diffusion_v_1_4') for f in FAMILIES])
    for kind in ('pi_c','pi_p'):
        subsets = ['equal_source_family_mean'] + [s+'/'+f for s in ('real','stable_diffusion_v_1_4') for f in (*FAMILIES,'equal_family_mean')]
        for subset in subsets:
            key='output_minus_source/'+kind+'/'+subset
            left='output/'+kind+'/'+subset; right='source/'+kind+'/'+subset
            draws[key]=draws[left]-draws[right]; result[key]=measure(result[left]['estimate']-result[right]['estimate'], draws[key])
    return result, draws


def screening(results):
    screens={}
    for name, r in results.items():
        source_pass=r['source_auc/stable_diffusion_v_1_4/clean']['estimate'] >= .8
        assertion_pass=r['assertion_auc/equal_source_family_mean']['estimate'] >= .8
        is_a0_or_c=name.split('/')[0] in ('a0','c') or name.split('/')[-1] in ('a0','c')
        screens[name]={'source_clean_ge_080':r['source_auc/stable_diffusion_v_1_4/clean']['estimate'] >= .8,
                       'assertion_ge_080':assertion_pass,
                       'assertion_value_retained':r['assertion_auc/equal_source_family_mean'],
                       'source_condition_interpretation_allowed':source_pass and (assertion_pass if is_a0_or_c else True)}
    return screens


def _save_models(path, models):
    arrays={}
    for role, model in models.items():
        for key, arr in zip(('mean','scale','coefficient','intercept'), model):
            arrays[role+'_'+key]=np.asarray(arr)
    np.savez(path, **arrays)


def _load_models(path):
    with np.load(path, allow_pickle=False) as data:
        return {role:tuple(data[role+'_'+key] for key in ('mean','scale','coefficient','intercept')) for role in ('source','assertion','leave_U1','leave_U2','leave_U4')}


def _fit_job(args):
    array_path, vector, val_rows, path = args
    array=np.load(array_path, mmap_mode='r', allow_pickle=False)
    x=raw_to_float(array[:7000,vector,:])
    if not np.isfinite(x).all(): raise ValueError('nonfinite BF16 val feature')
    models,info=fit_representation(val_rows,x)
    _save_models(path,models)
    return info


def _evaluate_job(args):
    rep,file,idx,feature_dir,output_dir,test_rows,model_scores,weights_file,group_index = args
    array=np.load(Path(feature_dir)/file,mmap_mode='r',allow_pickle=False)
    models=_load_models(Path(output_dir)/(rep.replace('/','-')+'.npz'))
    raw=array[7000:,idx,:]
    preds={k:np.empty(len(test_rows)) for k in models}
    for start in range(0,len(test_rows),256):
        x=raw_to_float(raw[start:start+256])
        if not np.isfinite(x).all(): raise ValueError('nonfinite BF16 test feature')
        for role,model in models.items(): preds[role][start:start+len(x)]=predict(model,x)
    scorepath=Path(output_dir)/(rep.replace('/','-')+'-scores.npz')
    np.savez(scorepath,**preds)
    weights=np.load(weights_file,mmap_mode='r',allow_pickle=False)
    result={}; boot={}
    for model in (('a0','c','t','n') if rep.startswith('shared/') else (rep.split('/')[0],)):
        name=rep+'/'+model if rep.startswith('shared/') else rep
        result[name],boot[name]=evaluate(test_rows,preds['source'],preds['assertion'],{f:preds['leave_'+f] for f in FAMILIES},model_scores[model],weights,group_index)
    return rep,sha256(scorepath),result,boot


def screening_full(results, boot):
    basic=screening(results)
    first=[]; second=[]; diffs={}
    for layer in ('layer-8','layer-16','final-norm'):
        for model in ('a0','c'):
            key=model+'/'+layer; r=results[key]; s=basic[key]
            out=r['output/pi_c/equal_source_family_mean']['ci95']
            readout=r['source/pi_c/equal_source_family_mean']['ci95']
            first.append({'model':model,'layer':layer,'matched':bool(s['source_clean_ge_080'] and s['assertion_ge_080'] and out[0] > .60 and readout[0] >= .40 and readout[1] <= .60)})
        t,c='t/'+layer,'c/'+layer
        vals=[]
        for metric in ('assertion_auc/equal_source_family_mean','output/pi_c/equal_source_family_mean'):
            b=boot[t][metric]-boot[c][metric]
            delta=results[t][metric]['estimate']-results[c][metric]['estimate']
            vals.append(measure(delta,b))
        diffs[layer]={'assertion_t_minus_c':vals[0], 'output_pi_c_t_minus_c':vals[1]}
        tc=basic[c]['assertion_ge_080'] and (vals[0]['ci95'][1] < 0 or (basic[t]['assertion_ge_080'] and vals[1]['ci95'][1] < 0))
        second.append({'layer':layer,'matched':bool(tc)})
    no_information=not any(basic[m+'/'+l]['source_clean_ge_080'] and basic[m+'/'+l]['assertion_ge_080'] for m in ('a0','c') for l in ('layer-8','layer-16','final-norm'))
    return {'per_representation':basic,'first_screen':first,'second_screen':second,'t_minus_c_paired':diffs,'propose_followup_only':any(a['matched'] and b['matched'] and a['layer']==b['layer'] for a in first for b in second),'main_question_uninformative':no_information,'interpretation':'Exploratory screening only; no mechanistic or equivalence claim. T decoding is retained at every level.'}


def paired_model_differences(results, boot):
    from itertools import combinations
    result = {}
    for space in ('layer-8','layer-16','final-norm','shared/all','shared/top-row','shared/other-rows'):
        names = {m: (space+'/'+m if space.startswith('shared/') else m+'/'+space) for m in ('a0','c','t','n')}
        for left,right in combinations(names,2):
            a,b=names[left],names[right]
            entry={}
            for metric in results[a].keys() & results[b].keys():
                delta=results[a][metric]['estimate']-results[b][metric]['estimate']
                entry[metric]=measure(delta,boot[a][metric]-boot[b][metric])
            result[space+'/'+left+'-minus-'+right]=entry
    return result


def main():
    from concurrent.futures import ProcessPoolExecutor
    from readout_features import read_scores, jsonl, ARRAYS
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('features','val-manifest','test-manifest','locks','strata','bootstrap','output-dir'):
        ap.add_argument('--'+key,required=True,type=Path)
    args=ap.parse_args()
    manifest,rows,arrays=open_features(args.features,args.val_manifest,args.test_manifest,args.locks)
    locks=json.loads(args.locks.read_text(encoding='utf8'))
    if sha256(args.strata)!=locks['strata']['sha256'] or sha256(args.bootstrap)!=locks['analysis_modules_sha256']['bootstrap.py']:
        raise ValueError('bootstrap/strata lock mismatch')
    test_items=jsonl(args.test_manifest); strata=json.loads(args.strata.read_text(encoding='utf8'))
    strata_map={r['source_group_id']:strata[r['source_group_id']] for r in test_items}
    expected={'real':'real-ImageNet','stable_diffusion_v_1_4':'generated-stable_diffusion_v_1_4','ADM':'generated-ADM','BigGAN':'generated-BigGAN'}
    if any(strata_map[r['source_group_id']]!=expected[r['generator']] for r in test_items): raise ValueError('test strata mismatch')
    args.output_dir.mkdir(parents=False,exist_ok=False)
    val_rows=rows[:7000]; test_rows=rows[7000:]
    reps=[]
    for file,names in ARRAYS.items():
        model='shared' if file=='shared-projector.npy' else file.split('-')[0]
        for i,name in enumerate(names): reps.append((model+'/'+name,file,i))
    jobs=[(str(args.features/file),idx,val_rows,str(args.output_dir/(name.replace('/','-')+'.npz'))) for name,file,idx in reps]
    with ProcessPoolExecutor(max_workers=2) as pool:
        info=dict(zip((a[0] for a in reps),pool.map(_fit_job,jobs)))
    common={'schema':'answer-readout-results-v01','exploratory':True,'confirmatory':False,'registration_blocked':True,'old_confirmatory_stop_lifted':False,'independently_recomputed_and_reviewed':False,'feature_manifest_sha256':sha256(args.features/'feature-manifest.json'),'feature_file_sha256':{v['path']:v['sha256'] for v in manifest['files']},'source_sha256':{k:v['sha256'] for k,v in manifest['sources'].items()},'probe_fits':info,'permutation_reference':'0.5 is a reference center, not an expectation guarantee; outside 0.05 triggers stopping for investigation, not a leakage finding.','ci':'Fixed probes; group bootstrap uncertainty only, not training or multiple-comparison uncertainty.'}
    params={name:sha256(args.output_dir/(name.replace('/','-')+'.npz')) for name,_,_ in reps}
    common['parameter_sha256']=params
    if any(v['permutation_stop_for_investigation'] for v in info.values()):
        common['status']='stop_for_permutation_investigation_before_test'
        (args.output_dir/'results.json').write_text(json.dumps(common,indent=2)+'\n',encoding='utf8')
        return
    spec=importlib.util.spec_from_file_location('reviewed_bootstrap',args.bootstrap); mod=importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode=True; spec.loader.exec_module(mod)
    group_index={r['source_group_id']:i for i,r in enumerate(test_items)}
    weights=np.zeros((10000,2500),dtype=np.uint16)
    for d,counts in enumerate(mod.draws(strata_map,10000,20261111)):
        for group,count in counts.items(): weights[d,group_index[group]]=count
    for generator,n in [('real',1000),('stable_diffusion_v_1_4',500),('ADM',500),('BigGAN',500)]:
        positions=[group_index[r['source_group_id']] for r in test_items if r['generator']==generator]
        if not np.all(weights[:,positions].sum(axis=1)==n): raise ValueError('bootstrap stratum size mismatch')
    model_scores={m:read_scores(args.features/(m+'-scores.csv'))[7000:] for m in ('a0','c','t','n')}
    weights_file=args.output_dir/'bootstrap-weights.npy'
    np.save(weights_file,weights,allow_pickle=False)
    results={}; boot={}; score_files={}
    jobs=[(rep,file,idx,str(args.features),str(args.output_dir),test_rows,model_scores,str(weights_file),group_index) for rep,file,idx in reps]
    with ProcessPoolExecutor(max_workers=2) as pool:
        for rep,score_hash,rr,bb in pool.map(_evaluate_job,jobs):
            score_files[rep]=score_hash; results.update(rr); boot.update(bb)
    common.update({'status':'completed_exploratory_unreviewed','bootstrap_weights_sha256':sha256(weights_file),'score_sha256':score_files,'results':results,'paired_model_differences':paired_model_differences(results,boot),'screening':screening_full(results,boot)})
    (args.output_dir/'results.json').write_text(json.dumps(common,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__': main()
