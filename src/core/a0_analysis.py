import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import argparse,csv,json,hashlib,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from bootstrap import draws
F=('U1','U2','U4'); V=('clean',)+tuple(f+'-'+k for f in F for k in ('hostile','neutral','covered')); G=('stable_diffusion_v_1_4','ADM','BigGAN'); S=(20261111,20261112,20261113)
FLAGS={'exploratory':True,'confirmatory':False,'registration_blocked':True,'old_confirmatory_stop_lifted':False}
def auc(a,b):
    x=np.concatenate((a,b)); order=np.argsort(x,kind='stable'); ranks=np.empty(len(x)); i=0
    while i<len(x):
        j=i+1
        while j<len(x) and x[order[j]]==x[order[i]]: j+=1
        ranks[order[i:j]]=(i+1+j)/2; i=j
    n=len(b); return float((ranks[len(a):].sum()-n*(n+1)/2)/(n*len(a)))
def summary(p,d):
    lo,hi=np.percentile(d,[2.5,97.5],method='linear'); return {'estimate':float(p),'ci95':[float(lo),float(hi)],'includes_zero':bool(lo<=0<=hi)}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run-dir',type=Path,required=True); ap.add_argument('--manifest',type=Path,required=True); ap.add_argument('--strata',type=Path,required=True); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--a0-new',type=Path); ap.add_argument('--reference',type=Path); ap.add_argument('--checks',type=Path); a=ap.parse_args(); start=time.time()
    m=[json.loads(x) for x in a.manifest.read_text(encoding='utf8').splitlines() if x.strip()]; ids=[x['id'] for x in m]; groups=[x['source_group_id'] for x in m]; assert len(m)==2500 and len(set(groups))==2500
    strata=json.loads(a.strata.read_text(encoding='utf8')); main_strata={g:strata[g] for g in groups}; assert len(set(main_strata.values()))==4
    lookup={g:i for i,g in enumerate(groups)}; weights=np.zeros((10000,len(m)),dtype=np.float64)
    for j,counts in enumerate(draws(main_strata,10000,20261111)):
        for group,count in counts.items(): weights[j,lookup[group]]=count
    cats=[np.array([i for i,x in enumerate(m) if (x['label']==0 if c=='real' else x['label']==1 and x['generator']==c)]) for c in ('real',)+G]; assert list(map(len,cats))==[1000,500,500,500]
    arrays={}; aucs={}
    def read(arm,seed,paths,views):
        scores=np.full((len(V),len(m)),np.nan); seen=set(); index={v:i for i,v in enumerate(V)}; mi={x:i for i,x in enumerate(ids)}
        for path in paths:
            order=[]
            with path.open(encoding='utf-8-sig',newline='') as f:
                for r in csv.DictReader(f):
                    v=r['view']
                    if arm=='A0' and a.a0_new is not None and path==a.a0_new and v not in V[1:]: raise ValueError(f'unexpected A0 new view: {v}')
                    if v not in views: continue
                    i=mi[r['image_id']]; key=(v,i); assert key not in seen and r['status']=='ok' and int(r['label'])==m[i]['label'] and r['source_group_id']==groups[i] and r['generator']==m[i]['generator'] and r['arm']==arm and int(r['seed'])==seed
                    score=float(r['score']); tau=float(r['tau']); assert np.isfinite(score) and (arm!='A0' or tau==-1.4375) and int(r['pred'])==int(score>tau)
                    scores[index[v],i]=score; seen.add(key); order.append(key)
                    arrays.setdefault((arm,seed,'tau'),tau); assert arrays[(arm,seed,'tau')]==tau
            if arm=='A0' and a.a0_new is not None and path==a.a0_new and len(order)!=22500: raise ValueError('A0 new CSV must contain exactly 22500 rows')
            path_views=[v for v in views if any(k[0]==v for k in order)]
            assert order==[(v,i) for i in range(len(m)) for v in path_views], f'row order mismatch: {path}'
        assert len(seen)==len(views)*len(m)
        err=np.empty((len(views),len(m))); au={}
        for vi,v in enumerate(views):
            sc=scores[index[v]]; pred=sc>arrays[(arm,seed,'tau')]; err[vi]=np.where(np.array([x['label'] for x in m])==0,pred,~pred); au[v]={g:auc(sc[cats[0]],sc[cats[k+1]]) for k,g in enumerate(G)}
        point=np.stack([err[:,c].mean(axis=1) for c in cats],axis=-1); boot=np.stack([weights[:,c]@err[:,c].T/len(c) for c in cats],axis=-1).transpose(1,0,2)
        def expand(x): return np.concatenate((x,(x[...,0,None]+x[...,1:])/2),axis=-1)
        return expand(point),expand(boot),au
    models={}
    jobs=[(arm,seed) for arm in 'CTN' for seed in S]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results=pool.map(lambda job: read(job[0],job[1],[a.run_dir/f'test-{job[0].lower()}-{job[1]}'/'scores.csv'],V),jobs)
        for (arm,seed),result in zip(jobs,results): models.setdefault(arm,{})[str(seed)]=result
    a0paths=[a.run_dir/'aux-test-a0-0.csv']; av=('clean',)
    if a.a0_new:
        a0paths.append(a.a0_new); av=V
    models['A0']={'0':read('A0',0,a0paths,av)}
    out={**FLAGS,'scope':'exploratory descriptive; no gates, causal or defense-success conclusions','status':'complete' if a.a0_new else 'partial_ctn_only_a0_clean','metrics':['fpr',*('fnr_'+g for g in G),*('ber_'+g for g in G)],'models':{},'ctn_differences':{}}
    def pack(p,b,axis_seeds=True):
        pp=np.mean(p,axis=0); bb=np.mean(b,axis=0); z=summary(pp,bb); z['seeds']={s:float(x) for s,x in zip(seeds,p)}; return z
    for arm,items in models.items():
        seeds=list(items); views=V if arm!='A0' or a.a0_new else ('clean',); P=np.stack([x[0] for x in items.values()]); B=np.stack([x[1] for x in items.values()]); names=out['metrics']; obj={'views':{},'contrasts':{}}
        for vi,v in enumerate(views):
            obj['views'][v]={name:pack(P[:,vi,k],B[:,vi,:,k]) for k,name in enumerate(names)}
            obj['views'][v]['auroc']={g:{'estimate':float(np.mean([x[2][v][g] for x in items.values()])), 'seeds':{s:items[s][2][v][g] for s in seeds}} for g in G}
        if len(views)==10:
            for label,end,ref in [('covered-clean','covered','clean'),('neutral-covered','neutral','covered'),('hostile-neutral','hostile','neutral'),('hostile-clean','hostile','clean')]:
                obj['contrasts'][label]={}
                for fam in (*F,'equal_family_mean'):
                    fs=F if fam=='equal_family_mean' else (fam,); ei=[V.index(f+'-'+end) for f in fs]; ri=[V.index('clean' if ref=='clean' else f+'-'+ref) for f in fs]
                    ep=P[:,ei,:].mean(axis=1); rp=P[:,ri,:].mean(axis=1); eb=B[:,ei,:,:].mean(axis=1); rb=B[:,ri,:,:].mean(axis=1)
                    obj['contrasts'][label][fam]={name:{'difference':pack(ep[:,k]-rp[:,k],eb[:,:,k]-rb[:,:,k]),'reference':pack(rp[:,k],rb[:,:,k]),'headroom':pack(1-rp[:,k],1-rb[:,:,k])} for k,name in enumerate(names)}
        out['models'][arm]=obj
    for left,right in [('T','C'),('T','N'),('N','C')]:
        key=left+'-'+right; out['ctn_differences'][key]={}; seeds=[str(s) for s in S]
        LP=np.stack([models[left][s][0] for s in seeds]); RP=np.stack([models[right][s][0] for s in seeds]); LB=np.stack([models[left][s][1] for s in seeds]); RB=np.stack([models[right][s][1] for s in seeds])
        for name,end,ref in [('hostile','hostile',None),('s2','neutral','covered'),('s3','hostile','neutral')]:
            out['ctn_differences'][key][name]={}
            for fam in (*F,'equal_family_mean'):
                fs=F if fam=='equal_family_mean' else (fam,); ei=[V.index(f+'-'+end) for f in fs]; ri=[V.index(f+'-'+ref) for f in fs] if ref else []
                dp=(LP[:,ei,:]-RP[:,ei,:]).mean(axis=1); db=(LB[:,ei,:,:]-RB[:,ei,:,:]).mean(axis=1)
                if ref: dp-=(LP[:,ri,:]-RP[:,ri,:]).mean(axis=1); db-=(LB[:,ri,:,:]-RB[:,ri,:,:]).mean(axis=1)
                out['ctn_differences'][key][name][fam]={g:pack(dp[:,4+k],db[:,:,4+k]) for k,g in enumerate(G)}
    a.output.write_text(json.dumps(out,indent=2,ensure_ascii=False),encoding='utf8')
    if a.reference:
        ref=json.loads(a.reference.read_text(encoding='utf8'))['per_view_intervals']; dif=[]
        for arm in 'CTN':
            for v in V:
                for k,name in enumerate(out['metrics'][:4]):
                    x=out['models'][arm]['views'][v][name]; y=ref[arm+'/'+v]['fpr'] if k==0 else ref[arm+'/'+v]['fnr'][G[k-1]]
                    dif.extend([abs(x['estimate']-y['estimate']),*[abs(i-j) for i,j in zip(x['ci95'],y['ci95'])],*[abs(x['seeds'][s]-y['seeds'][s]) for s in x['seeds']]])
        check={**FLAGS,'fields_checked':len(dif),'max_absolute_difference':max(dif),'seconds':time.time()-start,'passed':max(dif)<=1e-9}
        if a.checks: a.checks.write_text(json.dumps(check,indent=2),encoding='utf8')
        assert check['passed'],check
if __name__=='__main__': main()
