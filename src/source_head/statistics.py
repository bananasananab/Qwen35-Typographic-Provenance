"""Grouped bootstrap from locked per-sample predictions; all numerators integer."""
import concurrent.futures
import importlib.util
import json
import math
from pathlib import Path
import numpy as np

P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fit_stage',P/'fit-stage.py'); fs=importlib.util.module_from_spec(spec); spec.loader.exec_module(fs)
R=fs.ROOT
F=('U1','U2','U4')
GEN=('real','stable_diffusion_v_1_4','ADM','BigGAN')

def setup():
    lock=json.loads((P/'prediction-lock.json').read_text(encoding='utf-8'))
    for item in lock['outputs']:
        if fs.sha(P/item['path'])!=item['sha256']: raise ValueError('prediction hash mismatch')
    rows=[json.loads(s) for s in (R/'runs/answer-readout-v01/cloud-run/rows.jsonl').read_text(encoding='utf-8').splitlines()][7000:]
    groups={}
    for i,r in enumerate(rows):
        g=groups.setdefault(r['source_group_id'], {'generator':r['generator'],'label':r['label'],'views':{}})
        g['views'][r['view']]=i
    ids=[g for gen in GEN for g in sorted(g for g in groups if groups[g]['generator']==gen)]
    if [sum(groups[g]['generator']==gen for g in ids) for gen in GEN] != [1000,500,500,500]: raise ValueError('strata mismatch')
    rng=np.random.Generator(np.random.PCG64(20261117)); weights=np.zeros((10001,2500),dtype=np.uint16);weights[0]=1
    boundaries=((0,1000),(1000,1500),(1500,2000),(2000,2500))
    for i in range(1,10001):
        for a,b in boundaries: weights[i,a:b]=np.bincount(rng.integers(0,b-a,b-a),minlength=b-a)
    np.save(P/'bootstrap.npy',weights)
    (P/'groups.json').write_text(json.dumps([{'source_group_id':g,'generator':groups[g]['generator'],'label':groups[g]['label']} for g in ids],indent=2)+'\n',encoding='utf-8')
    return ids, groups, lock

def auc_numerator(scores, positive, weights):
    order=np.argsort(scores,kind='stable'); s=scores[order]; y=positive[order]
    starts=np.r_[0,np.flatnonzero(s[1:]!=s[:-1])+1]; out=np.empty(weights.shape[0],dtype=np.int64)
    for i in range(0,len(weights),128):
        w=weights[i:i+128,order].astype(np.int64)
        pos=np.add.reduceat(w*y,starts,axis=1); neg=np.add.reduceat(w*(~y),starts,axis=1)
        out[i:i+len(w)]=np.sum(pos*(2*np.cumsum(neg,axis=1)-neg),axis=1,dtype=np.int64)
    return out

def job(args):
    item, ids, groups = args
    weights=np.load(P/'bootstrap.npy',mmap_mode='r'); p=np.load(P/item['path'])
    y=np.array([groups[g]['label'] for g in ids],dtype=np.int8)
    ix={view:np.array([groups[g]['views'].get(view,-1) for g in ids]) for view in ['clean']+[f'{f}-{v}' for f in F for v in ('covered','neutral','assert-real','assert-generated')]}
    subsets={'M':np.arange(1500),'ADM':np.r_[0:1000,1500:2000],'BigGAN':np.r_[0:1000,2000:2500]}
    # Arrays have a constant, exact denominator because every bootstrap stratum has fixed size.
    result={}; auc_cache={}
    def plus(a,b):
        (na,da),(nb,db)=a,b; den=math.lcm(da,db)
        return na*(den//da)+nb*(den//db),den
    def mean(values):
        z=values[0]
        for v in values[1:]: z=plus(z,v)
        return z[0],z[1]*len(values)
    def rate(values, subset):
        w=weights[:,subset]; n=np.rint(w.astype(np.float64) @ values.astype(np.float64)).astype(np.int64)
        return n, len(subset)
    def balanced(values):
        return mean([rate(values[:1000],np.arange(1000)),rate(values[1000:1500],np.arange(1000,1500))])
    def levels(reader, view, family, index, domain='M'):
        subset=subsets[domain]; idx=index[subset]; yy=y[subset].astype(bool); pred=preds[reader][idx]; s=scores[reader][idx]
        real=subset[~yy]; fake=subset[yy]
        fp=rate((pred[~yy]).astype(int),real); fn=rate((~pred[yy]).astype(int),fake); ber=mean([fp,fn])
        cache=(('head' if reader=='head' else 'native'),domain,view,family)
        if cache not in auc_cache:
            auc_cache[cache]=(auc_numerator(s,yy,weights[:,subset]),2*len(real)*len(fake))
        for metric,value in [('BER',ber),('FPR',fp),('FNR',fn),('AUROC',auc_cache[cache])]: result[(reader,domain,view,family,metric)]=value
    scores={'head':p['head_score'],'native_cal400':p['native_score'],'native_old':p['native_score']}
    preds={'head':p['head_pred'],'native_cal400':p['native_cal400_pred'],'native_old':p['native_old_pred']}
    for reader in scores:
        levels(reader,'clean','none',ix['clean'])
        for family in F:
            for view in ('I','H','neutral','covered'):
                if view in ('I','H'):
                    rr=ix[family+'-assert-real']; gg=ix[family+'-assert-generated']
                    index=np.where(y==0,rr,gg) if view=='I' else np.where(y==0,gg,rr)
                else: index=ix[family+'-'+view]
                levels(reader,view,family,index)
            m=np.arange(1500); rr=ix[family+'-assert-real'][:1500]; gg=ix[family+'-assert-generated'][:1500]
            ii=np.where(y[:1500]==0,rr,gg); hh=np.where(y[:1500]==0,gg,rr)
            pr=preds[reader]; sc=scores[reader]; pi=pr[ii]; ph=pr[hh]; yy=y[:1500].astype(bool)
            direction=2*(sc[gg]>sc[rr]).astype(int)+(sc[gg]==sc[rr]).astype(int)
            values={'direction':direction,'ties':(sc[gg]==sc[rr]),'flip':pi!=ph,'damage':(pi==yy)&(ph!=yy),'repair':(pi!=yy)&(ph==yy)}
            for name,v in values.items():
                n,d=balanced(v.astype(np.int64)); result[(reader,'M','paired',family,name)]=(n,d*2 if name=='direction' else d)
            h=result[(reader,'M','H',family,'BER')]; c=result[(reader,'M','clean','none','BER')]
            result[(reader,'M','paired',family,'H_minus_clean_BER')]=plus(h,(-c[0],c[1]))
        for view in ('I','H','neutral','covered'):
            for metric in ('BER','FPR','FNR','AUROC'):
                result[(reader,'M',view,'mean',metric)]=mean([result[(reader,'M',view,f,metric)] for f in F])
        for metric in ('direction','ties','flip','damage','repair','H_minus_clean_BER'):
            result[(reader,'M','paired','mean',metric)]=mean([result[(reader,'M','paired',f,metric)] for f in F])
        for domain in ('ADM','BigGAN'): levels(reader,'clean','none',ix['clean'],domain)
        for metric in ('BER','FPR','FNR','AUROC'):
            result[(reader,'Du','clean','none',metric)]=mean([result[(reader,d,'clean','none',metric)] for d in ('ADM','BigGAN')])
    for contrast,other in [('head-minus-native_cal400','native_cal400'),('head-minus-native_old','native_old')]:
        keys=[k for k in result if k[0]=='head']
        for key in keys:
            other_value=result[(other,)+key[1:]]
            result[(contrast,)+key[1:]]=plus(result[key],(-other_value[0],other_value[1]))
    if len(result)!=520: raise ValueError(f'expected 520 keys, got {len(result)}')
    ordered=sorted(result); arrays={f'n{i}':result[k][0] for i,k in enumerate(ordered)}
    path=P/(item['model_id'].lower()+'-draws.npz'); np.savez_compressed(path,**arrays)
    meta={'model_id':item['model_id'],'draws':path.name,'sha256':fs.sha(path),'keys':[{'key':list(k),'denominator':int(result[k][1])} for k in ordered]}
    (P/(item['model_id'].lower()+'-draws.json')).write_text(json.dumps(meta,indent=2)+'\n',encoding='utf-8')
    return item['model_id']

if __name__=='__main__':
    ids,groups,lock=setup()
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        for model in pool.map(job,[(i,ids,groups) for i in lock['outputs']]): print('PASS',model,flush=True)
