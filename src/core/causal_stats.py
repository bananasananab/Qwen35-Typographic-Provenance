"""Causal readouts and group-level statistics, no fitting or selection."""
import numpy as np
from causal_kernels import win
from readout_metrics import bootstrap_auc
from causal_io import CONDITIONS

PAIRS={'A':(5,6),'Z':(9,10),'N':(11,12),'F':(13,14)}
CATS={'A':(5,6),'Z':(9,10),'N':(11,12),'S':(15,16),'SZ':(17,18)}
QUANTILES={'q01':.01,'q25':.25,'median':.5,'q75':.75,'q99':.99}


def bf32(a):
    return (np.asarray(a,dtype=np.uint32)<<16).view(np.float32)


def quant(x):
    x=np.asarray(x,dtype=float)
    if not len(x): return None
    return {'n':int(len(x)),'mean':float(np.mean(x)),'q01':float(np.quantile(x,.01,method='linear')),'q25':float(np.quantile(x,.25,method='linear')),'median':float(np.median(x)),'q75':float(np.quantile(x,.75,method='linear')),'q99':float(np.quantile(x,.99,method='linear'))}


def weighted_quantiles(values, group_indices, weights, quantiles):
    """Linear quantiles of group-resampled rows without expanding any draw."""
    values=np.asarray(values,dtype=float); group_indices=np.asarray(group_indices,dtype=int)
    order=np.argsort(values,kind='stable'); values=values[order]; group_indices=group_indices[order]
    result=np.empty((len(weights),len(quantiles)),dtype=float)
    for start in range(0,len(weights),128):
        cumulative=np.cumsum(weights[start:start+128,group_indices],axis=1,dtype=np.int32)
        totals=cumulative[:,-1]
        if np.any(totals==0): return None
        for j,q in enumerate(quantiles):
            ranks=(totals-1)*q; lower=np.floor(ranks).astype(np.int32); upper=np.ceil(ranks).astype(np.int32)
            li=np.sum(cumulative<=lower[:,None],axis=1); ui=np.sum(cumulative<=upper[:,None],axis=1)
            a,b=values[li],values[ui]; fraction=ranks-lower; difference=b-a
            result[start:start+len(totals),j]=np.where(fraction>=.5,b-difference*(1-fraction),a+difference*fraction)
    return result


def add_distribution(metrics, name, values, group_indices, weights):
    """Add mean and frozen quantiles with group-level draws; undefined values are recorded."""
    pairs=[(float(v),g) for v,g in zip(values,group_indices) if v is not None]
    if not pairs: return {'undefined_rows':len(values),'bootstrap_available':False,'reason':'no mathematically defined values'}
    v=np.array([p[0] for p in pairs]); groups=np.array([p[1] for p in pairs]); q=list(QUANTILES.values())
    draws=weighted_quantiles(v,groups,weights,q)
    if draws is None: return {'undefined_rows':len(values)-len(pairs),'bootstrap_available':False,'reason':'at least one draw has no defined values'}
    means=np.empty(len(weights))
    for start in range(0,len(weights),128):
        w=np.asarray(weights[start:start+128,groups],dtype=float);means[start:start+len(w)]=(w@v)/w.sum(axis=1)
    metrics[name+'/mean']=(float(np.mean(v)),means)
    point=np.quantile(v,q,method='linear')
    for j,label in enumerate(QUANTILES): metrics[name+'/'+label]=(float(point[j]),draws[:,j])
    return {'undefined_rows':len(values)-len(pairs),'bootstrap_available':True,'reason':'zero denominator makes a ratio undefined' if len(values)!=len(pairs) else None}


def recover(states, probes):
    params={}
    for name,path in probes.items():
        with np.load(path,allow_pickle=False) as p:
            params[name]={k:np.asarray(p[k],dtype=float) for k in ('mean','std','zero','coef','intercept')}
    pred=np.empty((len(states),4),float)
    for start in range(0,len(states),128):
        end=min(start+128,len(states))
        for pos,names in enumerate((('layer8_source','layer8_assertion'),('final_source','final_assertion'))):
            h=bf32(states[start:end,pos]).astype(np.float64)
            if not np.isfinite(h).all(): raise ValueError('nonfinite BF16 state')
            for j,name in enumerate(names):
                p=params[name]; z=p['zero'].astype(bool); v=np.zeros_like(p['coef'])
                np.divide(p['coef'],p['std'],out=v,where=~z)
                pred[start:end,2*pos+j]=(h-p['mean'])@v+p['intercept']
    if not np.isfinite(pred).all(): raise ValueError('nonfinite probe score')
    return pred


def checks(job, pred, states, idx, weights=None, metrics=None):
    cal=job['cal']; gs=cal['gS']; ga=cal['gA']; rows=job['rows']; scores=job['scores']; n=len(idx)
    self_fail={}
    for name,c,b in [('R',7,1),('G',8,2)]:
        bad=[]
        for g in range(n):
            x,y=idx[g,c],idx[g,b]
            if not np.array_equal(states[x],states[y]) or not np.array_equal(job['logits'][x].view(np.uint64),job['logits'][y].view(np.uint64)) or scores[x]!=scores[y]: bad.append(g)
        self_fail[name]={'count':len(bad),'group_indices':bad}
    actual=np.empty((n,19)); actual.fill(np.nan)
    rec={5:1,6:2,9:1,10:2,11:1,12:2,13:1,14:2,15:0,16:0,17:0,18:0}
    for c,b in rec.items():
        for g in range(n):
            a=bf32(states[idx[g,c],0]).astype(float); r=bf32(states[idx[g,b],0]).astype(float)
            actual[g,c]=np.linalg.norm(a-r)
    report={}; dose={}
    for name,cs in CATS.items():
        bad=[]; coordinate=[]; normerr=[]; d=[]; relative=[]; natural=[]; donor_distance=[]; written=[]; rms=[]
        for g in range(n):
            for c in cs:
                i=idx[g,c]; b=rec[c]; base=idx[g,b]; target=pred[base,:2].copy()
                if c==5: target[1]=pred[idx[g,2],1]
                if c==6: target[1]=pred[idx[g,1],1]
                if c==15: target[0]+=gs/2
                if c==16: target[0]-=gs/2
                err=np.abs(pred[i,:2]-target)/[gs,ga]; coordinate.append(err.tolist())
                fail=bool(np.any(err>.02)); ne=None
                if c in (9,10,11,12,17,18):
                    target_c={9:5,10:6,11:5,12:6,17:15,18:16}[c]
                    targetnorm=actual[g,target_c]; ctrl=actual[g,c]
                    ne=abs(ctrl-targetnorm)/targetnorm if targetnorm!=0 else (0. if ctrl==0 else None)
                    fail |= (ctrl!=0 if targetnorm==0 else ne>.10)
                    normerr.append(ne)
                if fail: bad.append({'group_index':g,'condition':CONDITIONS[c],'source_error_scaled':float(err[0]),'assertion_error_scaled':float(err[1]),'relative_norm_error':ne})
                h=bf32(states[i,0]).astype(float); hr=bf32(states[base,0]).astype(float)
                rn=np.linalg.norm(hr); d.append(actual[g,c]); relative.append(actual[g,c]/rn if rn else None)
                dn=np.linalg.norm(bf32(states[idx[g,2],0]).astype(float)-bf32(states[idx[g,1],0]).astype(float))
                natural.append(actual[g,c]/dn if dn and b in (1,2) else None)
                donor=idx[g,2 if b==1 else 1] if b in (1,2) else None
                if donor is not None: donor_distance.append(np.linalg.norm(h-bf32(states[donor,0]).astype(float)))
                written.append(np.linalg.norm(h)); rms.append(np.sqrt(np.mean(h*h)))
        report[name]={'rows':2*n,'fail_count':len(bad),'failure_rate':len(bad)/(2*n),'failures':bad,'source_scaled_error':quant(np.array(coordinate)[:,0]),'assertion_scaled_error':quant(np.array(coordinate)[:,1]),'relative_norm_error':quant([x for x in normerr if x is not None]),'zero_target_nonzero_control_count':sum(x is None for x in normerr)}
        dose[name]={'actual_norm':quant(d),'relative_recipient':quant([x for x in relative if x is not None]),'relative_natural_pair':quant([x for x in natural if x is not None]),'donor_distance':quant(donor_distance),'written_norm':quant(written),'written_rms':quant(rms)}
        audit=[rows[idx[g,c]] for g in range(n) for c in cs]
        dose[name]['neighbour_writeback']={'flip_count':quant([x['flip_count'] for x in audit]),
            'repair_l2':quant([x['repair_l2'] for x in audit]),
            'anchor_distance_nearest':quant([x['anchor_distance_nearest'] for x in audit]),
            'anchor_distance_final':quant([x['anchor_distance_final'] for x in audit]),
            'actual_vs_nominal_norm':quant([x['actual_vs_nominal_norm'] for x in audit if x['actual_vs_nominal_norm'] is not None]),
            'actual_vs_nearest_norm':quant([x['actual_vs_nearest_norm'] for x in audit if x['actual_vs_nearest_norm'] is not None]),
            'relative_norm_change_from_nearest':quant([x['relative_norm_change_from_nearest'] for x in audit if x['relative_norm_change_from_nearest'] is not None]),
            'nearest_nominal_cosine':quant([x['nearest_nominal_cosine'] for x in audit if x['nearest_nominal_cosine'] is not None]),
            'actual_nominal_cosine':quant([x['actual_nominal_cosine'] for x in audit if x['actual_nominal_cosine'] is not None]),
            'pair_antisymmetry_nearest':quant([x['pair_antisymmetry_nearest'] for x in audit if x.get('pair_antisymmetry_nearest') is not None]),
            'pair_antisymmetry_final':quant([x['pair_antisymmetry_final'] for x in audit if x.get('pair_antisymmetry_final') is not None]),
            'solver_end_reasons':{reason:sum(x['solver_end_reason']==reason for x in audit) for reason in sorted({x['solver_end_reason'] for x in audit})}}
        dose[name]['undefined_rows']={'relative_recipient':sum(x is None for x in relative),'relative_natural_pair':sum(x is None for x in natural),'donor_distance':2*n-len(donor_distance)}
        grouped=[g for g in range(n) for _ in cs]
        if weights is not None:
            dose[name]['bootstrap']={}
            for field,values in [('actual_norm',d),('relative_recipient',relative),('relative_natural_pair',natural),('donor_distance',donor_distance),('written_norm',written),('written_rms',rms)]:
                if values: dose[name]['bootstrap'][field]=add_distribution(metrics,f'dose/{name}/{field}',values,grouped,weights)
                else: dose[name]['bootstrap'][field]={'bootstrap_available':False,'reason':'no natural source donor' if name in ('S','SZ') else 'no applicable values'}
        # Old-val range is optional diagnostic evidence, never a selection rule.
        ranges=cal.get('old_val_ranges',{}).get(name,{})
        dose[name]['old_val_reference_available']=bool(ranges)
        profile_name='assertion' if name in ('A','Z','N') else 'clean'
        profile=cal.get('natural_l8_profile',{}).get(profile_name,{})
        dose[name]['old_val_reference']={'definition':'old-val natural L8 recipient states, not old interventions','views':profile.get('views','six assertion views' if profile_name=='assertion' else ['clean']),'count':profile.get('count',6000 if profile_name=='assertion' else 1000),'language_sha256':cal.get('language',{}).get('sha256')} if ranges else None
        dose[name]['other_old_val_reference_reason']='old intervention, donor and perturbation ratios are not available from natural-state captures'
        for key,vals in [('actual_norm',d),('relative_recipient',relative),('relative_natural_pair',natural),('donor_distance',donor_distance),('written_norm',written),('written_rms',rms)]:
            if key in ('written_norm','written_rms') and key in ranges:
                vals=[x for x in vals if x is not None]; lo,hi=ranges[key]
                outside=(np.array(vals)<lo)|(np.array(vals)>hi)
                dose[name][key]['outside_old_val_01_99_fraction']=float(np.mean(outside)) if vals else None
                if weights is not None and vals:
                    metrics[f'dose/{name}/{key}/outside_old_val_fraction']=(float(np.mean(outside)),draws_mean(outside.astype(float),weights[:,grouped]))
    full_values={k:[] for k in ('actual_norm','relative_recipient','relative_natural_pair','donor_distance','written_norm','written_rms')}; full_bytes_mismatch=[]
    for g in range(n):
        for c,donor,recipient in ((13,2,1),(14,1,2)):
            h=bf32(states[idx[g,c],0]).astype(float); rec_h=bf32(states[idx[g,recipient],0]).astype(float); donor_h=bf32(states[idx[g,donor],0]).astype(float)
            length=actual[g,c]; rn=np.linalg.norm(rec_h); dn=np.linalg.norm(donor_h-rec_h)
            full_values['actual_norm'].append(length);full_values['relative_recipient'].append(length/rn if rn else None);full_values['relative_natural_pair'].append(length/dn if dn else None)
            full_values['donor_distance'].append(np.linalg.norm(h-donor_h));full_values['written_norm'].append(np.linalg.norm(h));full_values['written_rms'].append(np.sqrt(np.mean(h*h)))
            if not np.array_equal(states[idx[g,c],0],states[idx[g,donor],0]): full_bytes_mismatch.append({'group_index':g,'condition':CONDITIONS[c]})
    dose['F']={key:quant([v for v in values if v is not None]) for key,values in full_values.items()}
    dose['F']['undefined_rows']={key:sum(v is None for v in values) for key,values in full_values.items()}
    dose['F']['old_val_reference_available']=False;dose['F']['other_old_val_reference_reason']='old full-state interventions are unavailable'
    if weights is not None: dose['F']['bootstrap']={key:add_distribution(metrics,'dose/F/'+key,values,[g for g in range(n) for _ in (13,14)],weights) for key,values in full_values.items()}
    flags={}
    for i,row in enumerate(rows):
        for key,value in row.items():
            if (key.endswith('_ok') or key.endswith('_failed') or key=='status') and (value is False or value is True and key.endswith('_failed') or key=='status' and value not in ('ok','success')):
                flags.setdefault(key,[]).append(i)
    return {'self':self_fail,'coordinate_norm':report,'full_state_exempt':True,'full_state_donor_byte_mismatches':full_bytes_mismatch,'reported_row_failure_indices':flags,'dose':dose,'injection_site_source_preservation':'operation check only; not independent evidence of information retention'}


def draws_mean(v,weights):
    result=np.empty(len(weights),dtype=float)
    for start in range(0,len(weights),256):
        w=np.asarray(weights[start:start+256],dtype=float)
        result[start:start+len(w)]=(w@v)/w.sum(axis=1)
    return result


def model_analysis(job, labels, weights, scientific, readout_path=None):
    idx=job['index']; states=np.load(job['language'],mmap_mode='r',allow_pickle=False)
    pred=recover(states,job['probes']); score=job['scores'][idx]; p=pred[idx]; n=len(labels)
    if readout_path: np.save(readout_path,pred,allow_pickle=False)
    result={}; diagnostic=checks(job,pred,states,idx,weights if scientific else None,result)
    if not scientific: return {'model_id':job['model_id'],'checks':diagnostic,'row_count':int(n*19)}
    descriptions={}
    def mean(name,values,mask=None):
        v=np.asarray(values,float); mask=np.ones(n,bool) if mask is None else mask
        point=float(np.mean(v[mask])); d=draws_mean(v[mask],weights[:,mask]); result[name]=(point,d)
    def auc(name, values, y, groups):
        point,d=bootstrap_auc(values,y,weights,groups,return_point=True); result[name]=(point,d)
    def desc(name,delta,base,scaled=True):
        delta=np.asarray(delta); original=np.asarray(base); new=original+delta
        descriptions[name]={'delta':quant(delta),'exact_zero_rate':float(np.mean(delta==0)),'flip_rate':float(np.mean((original>0)!=(new>0)))}
        iqr=job['cal']['native_clean_iqr']
        descriptions[name]['delta_over_old_iqr']=quant(delta/iqr) if scaled and iqr is not None and iqr>0 else None
        for subgroup,mask in [('all',np.ones(n,bool)),('real',labels==0),('generated',labels==1)]:
            group_indices=np.flatnonzero(mask)
            bootstrap=weighted_quantiles(delta[mask],group_indices,weights,list(QUANTILES.values()))
            point=np.quantile(delta[mask],list(QUANTILES.values()),method='linear')
            scaled_values=delta[mask]/iqr if scaled and iqr is not None and iqr>0 else None
            scaled_bootstrap=weighted_quantiles(scaled_values,group_indices,weights,list(QUANTILES.values())) if scaled_values is not None else None
            scaled_point=np.quantile(scaled_values,list(QUANTILES.values()),method='linear') if scaled_values is not None else None
            for j,key in enumerate(QUANTILES):
                result[f'delta/{name}/{subgroup}/raw_{key}']=(float(point[j]),bootstrap[:,j])
                if scaled_values is not None:
                    result[f'delta/{name}/{subgroup}/old_iqr_{key}']=(float(scaled_point[j]),scaled_bootstrap[:,j])
            mean(f'delta/{name}/{subgroup}/raw_mean',delta,mask)
            mean(f'delta/{name}/{subgroup}/zero_rate',delta==0,mask)
            mean(f'delta/{name}/{subgroup}/flip_rate',(original>0)!=(new>0),mask)
            if scaled and iqr is not None and iqr>0: mean(f'delta/{name}/{subgroup}/old_iqr_mean',delta/iqr,mask)
        for subgroup,mask in [('real',labels==0),('generated',labels==1)]:
            descriptions[name][subgroup]={'delta':quant(delta[mask]),'delta_over_old_iqr':quant(delta[mask]/iqr) if scaled and iqr is not None and iqr>0 else None,'exact_zero_rate':float(np.mean(delta[mask]==0)),'flip_rate':float(np.mean((original[mask]>0)!=(new[mask]>0)))}
    groups=np.arange(n)
    for ci,c in enumerate(CONDITIONS):
        err=((score[:,ci]>0)!=labels); real=labels==0; fake=~real
        mean(f'native/{c}/fpr',err,real); mean(f'native/{c}/fnr',err,fake)
        point=(result[f'native/{c}/fpr'][0]+result[f'native/{c}/fnr'][0])/2
        draw=(result[f'native/{c}/fpr'][1]+result[f'native/{c}/fnr'][1])/2
        result[f'native/{c}/ber']=(point,draw)
    base_r=score[:,1]; base_g=score[:,2]
    responses={}; directions={}
    for name,(r,g) in PAIRS.items():
        dr=score[:,r]-base_r; dg=base_g-score[:,g]
        directions[name]=(win(dr),win(dg)); responses[name]=(win(dr)+win(dg))/2
        desc(name+'/R_to_G',dr,base_r); desc(name+'/G_to_R',-dg,base_g)
        for subset,mask in [('all',np.ones(n,bool)),('real',labels==0),('generated',labels==1)]:
            mean(f'{subset}/{name}/R_to_G',directions[name][0],mask); mean(f'{subset}/{name}/G_to_R',directions[name][1],mask); mean(f'{subset}/{name}/R',responses[name],mask)
    for subset,mask in [('all',np.ones(n,bool)),('real',labels==0),('generated',labels==1)]:
        for direction in ('R','R_to_G','G_to_R'):
            a=result[f'{subset}/A/{direction}']; z=result[f'{subset}/Z/{direction}']; ne=result[f'{subset}/N/{direction}']
            for suffix,x in [('-0.5',(a[0]-.5,a[1]-.5)),('-Z',(a[0]-z[0],a[1]-z[1])),('-N',(a[0]-ne[0],a[1]-ne[1])),('E',(a[0]-(z[0]+ne[0])/2,a[1]-(z[1]+ne[1])/2))]: result[f'{subset}/A/{direction}{suffix}']=x
    for name,(plus,minus) in {'S':(15,16),'SZ':(17,18)}.items():
        val=win(score[:,plus]-score[:,minus]);
        for subset,mask in [('all',np.ones(n,bool)),('real',labels==0),('generated',labels==1)]: mean(f'{subset}/{name}/R',val,mask)
        desc(name+'/plus_vs_clean',score[:,plus]-score[:,0],score[:,0]);desc(name+'/minus_vs_clean',score[:,minus]-score[:,0],score[:,0]);desc(name+'/plus_vs_minus',score[:,plus]-score[:,minus],score[:,minus])
    for subset in ('all','real','generated'):
        a=result[f'{subset}/S/R']; b=result[f'{subset}/SZ/R']; result[f'{subset}/S/R-0.5']=(a[0]-.5,a[1]-.5);result[f'{subset}/S/E']=(a[0]-b[0],a[1]-b[1])
    for pos,name in [(0,'layer8'),(2,'final')]:
        for c in range(5): auc(f'probe/{name}/source/{CONDITIONS[c]}',p[:,c,pos],labels,groups)
        hostile=np.where(labels==0,p[:,2,pos],p[:,1,pos]); auc(f'probe/{name}/source/hostile',hostile,labels,groups)
        auc(f'probe/{name}/assertion/RG',np.r_[p[:,1,pos+1],p[:,2,pos+1]],np.r_[np.zeros(n),np.ones(n)],np.r_[groups,groups])
    for name,(r,g) in PAIRS.items():
        for c,sub in [(r,'R'),(g,'G')]: auc(f'probe/final/source/{name}/{sub}',p[:,c,2],labels,groups)
        hostile=np.where(labels==0,p[:,g,2],p[:,r,2]);auc(f'probe/final/source/{name}/hostile',hostile,labels,groups)
        ar=win(p[:,r,3]-p[:,1,3]); ag=win(p[:,2,3]-p[:,g,3])
        for sub,v in [('R_to_G',ar),('G_to_R',ag),('R',(ar+ag)/2)]:
            for subset,mask in [('all',np.ones(n,bool)),('real',labels==0),('generated',labels==1)]: mean(f'{subset}/probe_final_assertion/{name}/{sub}',v,mask)
    for c in range(15,19): auc(f'probe/final/source/{CONDITIONS[c]}',p[:,c,2],labels,groups)
    quality={name:result[name][0]>=.8 for name in ('probe/layer8/source/baseline_clean','probe/layer8/assertion/RG')}
    return {'model_id':job['model_id'],'metrics':result,'descriptions':descriptions,'checks':diagnostic,'quality':quality,'row_count':int(n*19)}
