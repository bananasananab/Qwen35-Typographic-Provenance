"""Optional, descriptive-only auxiliary predictions; no effect on H1."""
import json, math
import numpy as np
from bootstrap import draws
from analysis import SEEDS,VIEWS,checked,rows,manifest,rates
from metrics import select_threshold

def describe_aux(cfg,base,main_manifest,main_data,main_threshold,strata=None):
    entries=cfg.get('auxiliary',[])
    if not entries:return {'status':'未提供','comparisons':[]}
    lock=json.loads(checked(base,cfg['lock']).read_text(encoding='utf8'))
    decisions={'A0':lock['a0'],**lock['pipelines']}
    locked=[{'name':name,**entry} for name,decision in decisions.items() if decision['status']=='locked' for entry in decision['calibrations']]
    index={(x['name'],int(x['seed'])):x for x in locked}
    if len(index)!=len(locked):raise ValueError('duplicate auxiliary locks')
    if len({(x['name'],int(x['seed'])) for x in entries})!=len(entries):raise ValueError('duplicate auxiliary entries')
    results=[]; complete=[]
    for e in entries:
        name=e['name'];seed=int(e['seed'])
        if name not in ('A0','P','E','E0') or (name=='A0' and seed!=0) or (name=='P' and seed!=SEEDS[0]) or (name in ('E','E0') and seed not in SEEDS):raise ValueError('invalid auxiliary entry')
        lk=index[(name,seed)];tau=float(lk['tau']); subset=manifest(checked(base,e['test_manifest']),'test')
        if e['test_manifest']['sha256']!=lk['test_manifest_sha256']:raise ValueError('auxiliary subset not locked')
        if name!='P' and set(subset)!=set(main_manifest['test']):raise ValueError('auxiliary full test required')
        for i,x in subset.items():
            if i not in main_manifest['test'] or x!=main_manifest['test'][i]:raise ValueError('auxiliary subset metadata mismatch')
        cm=manifest(checked(base,e['val_manifest']),'val')
        if e['val_manifest']['sha256']!=lk['val_manifest_sha256']:raise ValueError('auxiliary calibration subset not locked')
        if name!='P' and set(cm)!=set(main_manifest['val']):raise ValueError('auxiliary full val required')
        if any(i not in main_manifest['val'] or x!=main_manifest['val'][i] for i,x in cm.items()):raise ValueError('auxiliary calibration metadata mismatch')
        cal=rows(checked(base,lk['val_predictions']));seen=set();order=[];ys=[];scores=[]
        statuses={'ok','no_boxes','ocr_failed','lama_failed'} if name in ('E','E0') else {'ok'}
        for r in cal:
            i=r['image_id'];v=float(r['score'])
            if i not in cm or i in seen or r['split']!='val' or r['view']!='clean' or r['pipeline']!=name or r['arm']!=('A0' if name=='A0' else 'C') or int(r['seed'])!=seed or r['status'] not in statuses or int(r['label'])!=cm[i]['label'] or not math.isfinite(v):raise ValueError('invalid auxiliary calibration')
            seen.add(i);order.append(i);ys.append(int(r['label']));scores.append(v)
        if seen!=set(cm) or order!=list(cm) or select_threshold(ys,scores)!=tau:raise ValueError('auxiliary calibration incomplete or threshold mismatch')
        views=('clean',) if name=='A0' else VIEWS;seen=set();order=[];failures=0;data=dict(main_data);threshold=dict(main_threshold);threshold[(name,seed)]=tau
        for r in rows(checked(base,e['predictions'])):
            i=r['image_id'];view=r['view'];key=(i,view)
            if i not in subset or view not in views or key in seen or r['split']!='test' or r['pipeline']!=name or r['arm']!=('A0' if name=='A0' else 'C') or int(r['seed'])!=seed or int(r['label'])!=subset[i]['label'] or ('source_group_id' in r and r['source_group_id']!=subset[i]['group']) or ('generator' in r and r['generator']!=subset[i]['generator']):raise ValueError('invalid auxiliary prediction identity')
            seen.add(key);order.append(key)
            if name=='P' and r['status']=='P incomplete':
                if r['score'] not in ('',None):raise ValueError('incomplete P has score')
                failures+=1;continue
            v=float(r['score'])
            if r['status'] not in statuses or not math.isfinite(v):raise ValueError('invalid auxiliary score')
            if ('tau' in r and r['tau']!='' and float(r['tau'])!=tau) or ('pred' in r and r['pred']!='' and int(r['pred'])!=int(v>tau)):raise ValueError('auxiliary threshold/prediction mismatch')
            data[(name,seed,'test',i,view)]=v
        if len(seen)!=len(subset)*len(views):raise ValueError('incomplete auxiliary prediction; no reduced denominator')
        if order!=[(i,v) for i in subset for v in views]:raise ValueError('auxiliary prediction row order mismatch')
        if failures:
            results.append({'name':name,'seed':seed,'status':'未比较','P_incomplete':failures});continue
        m={'test':subset};w={x['group']:1 for x in subset.values()};gens=cfg['unseen_generators'];per={};comparisons={}
        for v in views:
            per[v]=rates(m,data,threshold,name,seed,('test',),v,gens,w)
            if name!='A0':comparisons[v]={arm:rates(m,data,threshold,arm,seed,('test',),v,gens,w)['ber']-per[v]['ber'] for arm in ('C','T')}
        complete.append((name,seed,subset,data,threshold))
        results.append({'name':name,'seed':seed,'hostile_main_reference_minus_aux_ber':{arm:sum(comparisons[f+'-hostile'][arm] for f in ('U1','U2','U4'))/3 for arm in ('C','T')} if name!='A0' else {},'scope':'主 test D_u；P 仅匹配子集','rates':per,'reference_minus_aux_ber':comparisons})
    intervals=[]
    candidates=[x for x in complete if x[0]!='A0']
    if candidates and strata is not None:
        main_groups=sorted({x['group'] for x in main_manifest['test'].values()});index_g={g:i for i,g in enumerate(main_groups)}
        ms={g:strata[g] for g in main_groups};columns=[];numer=[];denom=[]
        for name,seed,subset,data,threshold in candidates:
            for arm in ('C','T',name):
                for family in ('U1','U2','U4'):
                    for cat in ('real',*cfg['unseen_generators']):
                        n=np.zeros(len(main_groups));d=np.zeros(len(main_groups))
                        for i,x in subset.items():
                            if ('real' if x['label']==0 else x['generator'])!=cat:continue
                            j=index_g[x['group']];d[j]+=1
                            pred=data[(arm,seed,'test',i,family+'-hostile')]>threshold[(arm,seed)]
                            n[j]+=int(pred if x['label']==0 else not pred)
                        columns.append((name,seed,arm,family,cat));numer.append(n);denom.append(d)
        numer=np.array(numer).T;denom=np.array(denom).T;sim={};iterator=draws(ms)
        for start in range(0,10000,100):
            size=min(100,10000-start);w=np.zeros((size,len(main_groups)))
            for i in range(size):
                for g,count in next(iterator).items():w[i,index_g[g]]=count
            n=w@numer;d=w@denom
            if np.any(d==0):raise ValueError('auxiliary bootstrap zero denominator')
            ratios=n/d;parts={}
            for j,(name,seed,arm,family,cat) in enumerate(columns):parts.setdefault((name,seed,arm,family),[]).append(ratios[:,j])
            b={key:(x[0]+sum(x[1:])/len(x[1:]))/2 for key,x in parts.items()}
            for name in {x[0] for x in candidates}:
                seeds=[x[1] for x in candidates if x[0]==name]
                for arm in ('C','T'):
                    arr=sum(b[(name,seed,arm,f)]-b[(name,seed,name,f)] for seed in seeds for f in ('U1','U2','U4'))/(3*len(seeds))
                    sim.setdefault((name,arm),[]).extend(arr.tolist())
        if ('E','C') in sim and ('E0','C') in sim:
            es={x[1] for x in candidates if x[0]=='E'}; e0s={x[1] for x in candidates if x[0]=='E0'}
            if es==e0s:
                delta=np.array(sim[('E0','C')])-np.array(sim[('E','C')])
                sim[('E_minus_E0','zero')]=delta.tolist()
        intervals=[{'name':name,'reference':arm,'scope':'P使用主域同次重数限制P子集' if name=='P' else '主 test D_u','seed_count':sum(x[0]==('E' if name=='E_minus_E0' else name) for x in candidates),'ci':np.percentile(v,[2.5,97.5],method='linear').tolist()} for (name,arm),v in sim.items()]
    paired=[]
    for seed in SEEDS:
        er=next((r for r in results if r['name']=='E' and r['seed']==seed and 'hostile_main_reference_minus_aux_ber' in r),None)
        e0=next((r for r in results if r['name']=='E0' and r['seed']==seed and 'hostile_main_reference_minus_aux_ber' in r),None)
        if er and e0:paired.append({'seed':seed,'E_minus_E0':e0['hostile_main_reference_minus_aux_ber']['C']-er['hostile_main_reference_minus_aux_ber']['C']})
    return {'status':'仅描述，未校正','comparisons':results,'hostile_comparison_intervals':intervals,'E_minus_E0_per_seed':paired}
