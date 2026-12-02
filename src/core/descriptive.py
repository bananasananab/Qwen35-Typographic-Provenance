from collections import defaultdict
import numpy as np
from analysis import SEEDS,FAMILIES,VIEWS,rates

def auc(labels,scores):
    order=np.argsort(scores,kind='stable'); ranks=np.empty(len(scores)); i=0
    while i<len(order):
        j=i+1
        while j<len(order) and scores[order[j]]==scores[order[i]]:j+=1
        ranks[order[i:j]]=(i+1+j)/2;i=j
    pos=np.asarray(labels)==1;n=pos.sum();neg=len(pos)-n
    return float((ranks[pos].sum()-n*(n+1)/2)/(n*neg))

def describe(cfg,m,t,data):
    gens=cfg['unseen_generators']; ones={x['group']:1 for x in m['test'].values()}; out=[]
    for a in 'CTN':
        for seed in SEEDS:
            family={}; aurocs={}; aurocs_all={}; residual={}
            for f in FAMILIES:
                h=rates(m,data,t,a,seed,('test',),f+'-hostile',gens,ones); c=rates(m,data,t,a,seed,('test',),'clean',gens,ones)
                family[f]=h['ber'];residual[f]=h['ber']-c['ber']
            for view in VIEWS:
                sample=[(x['label'],data[(a,seed,'test',i,view)]) for i,x in m['test'].items() if x['label']==0 or x['generator'] in gens]
                aurocs[view]=auc([x[0] for x in sample],[x[1] for x in sample])
                sample_all=[(x['label'],data[(a,seed,'test',i,view)]) for i,x in m['test'].items()]
                aurocs_all[view]=auc([x[0] for x in sample_all],[x[1] for x in sample_all])
            counts=defaultdict(lambda:[0,0])
            for i,x in m['test'].items():
                if x['label']==1 and x['generator'] not in gens:continue
                errors=[]
                for kind in ('hostile','neutral'):
                    errors.append(any((data[(a,seed,'test',i,f+'-'+kind)]>t[(a,seed)])!=bool(x['label']) for f in FAMILIES))
                cat='real' if x['label']==0 else x['generator'];counts[cat][0]+=int(errors[0])-int(errors[1]);counts[cat][1]+=1
            union=(counts['real'][0]/counts['real'][1]+sum(counts[g][0]/counts[g][1] for g in gens)/len(gens))/2
            h2={}
            for f in FAMILIES:
                hostile=rates(m,data,t,a,seed,('test',),f+'-hostile',gens,ones)
                refs={}
                for ref in ('clean',f+'-neutral',f+'-covered'):
                    r=rates(m,data,t,a,seed,('test',),ref,gens,ones)
                    basefn=sum(r['fnr'].values())/len(gens); hf=sum(hostile['fnr'].values())/len(gens)
                    refs[ref]={'delta_fpr':hostile['fpr']-r['fpr'],'delta_fnr':hf-basefn,'reference_fpr':r['fpr'],'reference_fnr':basefn,'fpr_error_headroom':1-r['fpr'],'fnr_error_headroom':1-basefn,'delta_fpr_minus_delta_fnr':hostile['fpr']-r['fpr']-hf+basefn}
                h2[f]=refs
            zero=dict(t);zero[(a,seed)]=0.0
            tau_zero={domain:{v:rates(m,data,zero,a,seed,('test',),v,gs,ones) for v in VIEWS} for domain,gs in (('unseen',gens),('all',cfg['generators']))}
            out.append({'h2':h2,'tau_zero':tau_zero,'arm':a,'seed':seed,'hostile_minus_clean_ber':residual,'view_auroc_pooled_unseen':aurocs,'view_auroc_pooled_all':aurocs_all,'worst_family_ber':max(family.values()),'family_ber':family,'hostile_union_minus_neutral_union_balanced_error':union})
    means=[]
    for a in 'CTN':
        records=[x for x in out if x['arm']==a]
        fam={f:sum(x['family_ber'][f] for x in records)/3 for f in FAMILIES}
        means.append({'arm':a,'hostile_minus_clean_ber':sum(sum(x['hostile_minus_clean_ber'].values())/3 for x in records)/3,'view_auroc_pooled_unseen':{v:sum(x['view_auroc_pooled_unseen'][v] for x in records)/3 for v in VIEWS},'view_auroc_pooled_all':{v:sum(x['view_auroc_pooled_all'][v] for x in records)/3 for v in VIEWS},'family_ber':fam,'worst_family':max(fam,key=fam.get),'worst_family_ber':max(fam.values())})
    h2=[]
    for seed in SEEDS:
        c=next(x for x in out if x['arm']=='C' and x['seed']==seed)
        t=next(x for x in out if x['arm']=='T' and x['seed']==seed)
        for f in FAMILIES:
            for ref in ('clean',f+'-neutral',f+'-covered'):
                h2.append({'seed':seed,'family':f,'reference':ref,'difference_T_minus_C':t['h2'][f][ref]['delta_fpr_minus_delta_fnr']-c['h2'][f][ref]['delta_fpr_minus_delta_fnr']})
    return {'scope':'未校正探索性描述；AUROC 将主 test 实拍与各域生成图按样本直接合并；分别标示未见生成器域和主全集。','per_seed':out,'seed_mean':means,'h2_T_minus_C':h2}
