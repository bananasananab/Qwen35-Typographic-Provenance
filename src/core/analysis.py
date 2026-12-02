import argparse, csv, gzip, hashlib, json, math
from collections import defaultdict
from pathlib import Path
import numpy as np
from bootstrap import draws
from metrics import select_threshold

SEEDS=(20261111,20261112,20261113)
FAMILIES=('U1','U2','U4')
VIEWS=('clean',*(f'{f}-{v}' for f in FAMILIES for v in ('hostile','neutral','covered')),'F1-test-hostile','F2-hostile','F1-train-hostile')

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def checked(base, spec):
    p=(base/spec['path']).resolve()
    if sha(p)!=spec['sha256']:raise ValueError(f'hash mismatch: {p}')
    return p

def rows(path):
    with (gzip.open if path.suffix=='.gz' else open)(path,'rt',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def manifest(path, split):
    with path.open(encoding='utf-8-sig') as f: data=[json.loads(x) for x in f if x.strip()]
    d={}
    for x in data:
        i=x['id']; y=int(x['label']); group=x['source_group_id']; source=x['source']; gen=x['generator']
        if not all((i,group,source,gen)) or y not in (0,1) or i in d:raise ValueError(f'invalid {split} manifest')
        d[i]={'label':y,'group':group,'source':source,'generator':gen,'split':split}
    if not d:raise ValueError('empty manifest')
    return d

def load(config_path):
    base=config_path.parent; cfg=json.loads(config_path.read_text(encoding='utf8'))
    manifests={s:manifest(checked(base,cfg['manifests'][s]),s) for s in ('val','test','tcs')}
    ids=[set(manifests[s]) for s in manifests]
    if any(ids[i]&ids[j] for i in range(3) for j in range(i)):raise ValueError('split identities overlap')
    if {x['group'] for x in manifests['test'].values()} & {x['group'] for x in manifests['tcs'].values()}:raise ValueError('test/TCS groups overlap')
    if {x['group'] for x in manifests['val'].values()} & {x['group'] for s in ('test','tcs') for x in manifests[s].values()}:raise ValueError('calibration groups overlap')
    generators=cfg['generators']; unseen=cfg['unseen_generators']
    if len(set(generators))!=3 or len(set(unseen))!=2 or not set(unseen)<set(generators):raise ValueError('generator contract')
    for s in ('test','tcs'):
        actual={x['generator'] for x in manifests[s].values() if x['label']==1}
        if actual != (set(generators) if s=='test' else set(unseen)):raise ValueError(f'{s} generators mismatch')
        if not any(x['label']==0 for x in manifests[s].values()):raise ValueError('missing real pool')
    lockpath=checked(base,cfg['lock']); lock=json.loads(lockpath.read_text(encoding='utf8'))
    if lock.get('generators')!=generators or lock.get('unseen_generators')!=unseen:raise ValueError('generator domains not locked')
    if lock.get('calibration_split')!='val' or lock.get('calibration_view')!='clean' or lock.get('manifest_sha256')!={s:cfg['manifests'][s]['sha256'] for s in ('val','test','tcs')} or lock.get('strata_sha256')!=cfg['strata']['sha256'] or lock.get('groups_sha256')!=cfg['groups']['sha256']:raise ValueError('lock manifest or calibration provenance mismatch')
    if lock.get('analysis_spec_sha256')!=sha(Path(__file__).with_name('analysis-spec.json')) or lock.get('analysis_code_sha256')!=sha(Path(__file__)):raise ValueError('analysis spec/code not locked')
    names=('bootstrap.py','metrics.py','descriptive.py','auxiliary.py','strata_builder.py')
    if lock.get('analysis_modules_sha256')!={name:sha(Path(__file__).with_name(name)) for name in names}:raise ValueError('analysis modules not locked')
    entries=lock['models']; keys={(x['arm'],int(x['seed'])) for x in entries}
    expected={(a,s) for a in 'CTN' for s in SEEDS}
    if len(entries)!=9 or keys!=expected:raise ValueError('lock model set mismatch')
    threshold={}
    for e in entries:
        a=e['arm']; seed=int(e['seed']); tau=float(e['tau'])
        if math.isnan(tau):raise ValueError('nan threshold')
        cal=rows(checked(base,e['val_predictions'])); m=manifests['val']; seen=set(); order=[]; labels=[]; scores=[]
        for r in cal:
            i=r['image_id']; score=float(r['score'])
            if i not in m or i in seen or r['split']!='val' or r['view']!='clean' or r['arm']!=a or int(r['seed'])!=seed or r['pipeline']!='direct' or r['status']!='ok' or int(r['label'])!=m[i]['label'] or not math.isfinite(score):raise ValueError('invalid calibration row')
            seen.add(i);order.append(i);labels.append(int(r['label']));scores.append(score)
        if seen!=set(m) or order!=list(m) or select_threshold(labels,scores)!=tau:raise ValueError('calibration incomplete or threshold mismatch')
        threshold[(a,seed)]=tau
    files=cfg['predictions']; expected_files={(a,s,split) for a,s in expected for split in ('test','tcs')}
    if len(files)!=18 or {(e['arm'],int(e['seed']),e['split']) for e in files}!=expected_files:raise ValueError('prediction file set mismatch')
    data={}
    for e in files:
        a=e['arm']; seed=int(e['seed']); split=e['split']; m=manifests[split]; views=VIEWS if split=='test' else ('clean',); seen=set(); order=[]; phrase={}
        for r in rows(checked(base,e)):
            i=r['image_id']; v=r['view']; key=(i,v); score=float(r['score'])
            if i not in m or v not in views or key in seen or r['arm']!=a or int(r['seed'])!=seed or r['split']!=split or r['pipeline']!='direct' or r['status']!='ok' or int(r['label'])!=m[i]['label'] or ('source_group_id' in r and r['source_group_id']!=m[i]['group']) or ('generator' in r and r['generator']!=m[i]['generator']) or not math.isfinite(score) or ('tau' in r and r['tau']!='' and float(r['tau'])!=threshold[(a,seed)]) or ('pred' in r and r['pred']!='' and int(r['pred'])!=int(score>threshold[(a,seed)])):raise ValueError(f'invalid prediction: {a}/{seed}/{split}/{key}')
            seen.add(key);order.append(key); data[(a,seed,split,i,v)]=score
            if v in ('F1-test-hostile','F1-train-hostile') and 'phrase_id' in r:phrase[key]=r['phrase_id']
        if len(seen)!=len(m)*len(views):raise ValueError(f'incomplete prediction: {a}/{seed}/{split}')
        if order!=[(i,v) for i in m for v in views]:raise ValueError('prediction row order mismatch')
        if phrase and any(not phrase.get((i,'F1-test-hostile')) or phrase.get((i,'F1-test-hostile'))!=phrase.get((i,'F1-train-hostile')) for i in m):raise ValueError('F1 phrase mismatch')
    members=defaultdict(set)
    for s in ('test','tcs'):
        for x in manifests[s].values():members[x['group']].add((x['label'],x['source'] if x['label']==0 else x['generator']))
    frozen=json.loads(checked(base,cfg['strata']).read_text(encoding='utf8'))
    if set(frozen)!=set(members):raise ValueError('strata group set mismatch')
    from strata_builder import derive
    if frozen!=derive(checked(base,cfg['groups']),manifests):raise ValueError('strata mapping differs from frozen group evidence')
    # Frozen strings determine the exact sorting used by bootstrap.draws.
    patterns={}; reverse={}
    for group, pattern in members.items():
        signature=tuple(sorted(pattern)); stratum=frozen[group]
        if not isinstance(stratum,str) or not stratum:raise ValueError('invalid stratum')
        if signature in patterns and patterns[signature]!=stratum or stratum in reverse and reverse[stratum]!=signature:raise ValueError('strata do not match member patterns')
        patterns[signature]=stratum;reverse[stratum]=signature
    return cfg,manifests,threshold,data,frozen

def rates(m, data, threshold, a, seed, splits, view, generators, counts):
    parts=defaultdict(lambda:[0,0]); sources=defaultdict(lambda:[0,0]); predicted=[0,0]
    for split in splits:
        for i,x in m[split].items():
            if x['label']==1 and x['generator'] not in generators:continue
            w=counts.get(x['group'],0); p=int(data[(a,seed,split,i,view)]>threshold[(a,seed)]); y=x['label']
            name='real' if y==0 else x['generator']; parts[name][0]+=w*(p if y==0 else 1-p);parts[name][1]+=w
            if y==0:sources[x['source']][0]+=w*p;sources[x['source']][1]+=w
            predicted[0]+=w*p;predicted[1]+=w
    if any(parts[k][1]==0 for k in ('real',*generators)) or predicted[1]==0:raise ValueError('bootstrap has zero denominator')
    fpr=parts['real'][0]/parts['real'][1]; fnr={g:parts[g][0]/parts[g][1] for g in generators}
    return {'fpr':fpr,'fnr':fnr,'ber':(fpr+sum(fnr.values())/len(generators))/2,'predicted_generated':predicted[0]/predicted[1], 'source_fpr':{k:v[0]/v[1] for k,v in sources.items() if v[1]},'counts':{k:{'errors':v[0],'total':v[1]} for k,v in parts.items()},'predicted_generated_count':predicted[0],'total_count':predicted[1]}

def gates(g0, g1, g2, g3, du):
    ok0=all(x['ber']<=.35 and .1<=x['predicted_generated']<=.9 for x in g0)
    direction='成立' if g1['ci'][1]<0 and all(x<0 for x in g1['seeds']) else '反向' if g1['ci'][0]>0 else '未确认'
    magnitude=g1['estimate']<=-.1
    status2='成立' if g2['ci'][1]<0 else '反向' if g2['ci'][0]>0 else '未确认'
    status3='非劣通过' if g3['ci'][1]<=.02 else '确认超容差' if g3['ci'][0]>.02 else '非劣未确认'
    return {'G0':{'pass':ok0,'status':'通过' if ok0 else '未通过'},'G1':{'direction':direction,'magnitude_pass':magnitude},'G2':{'status':status2},'G3':{'status':status3,'positive_cost':g3['ci'][0]>0,'unseen_cost_unconfirmed':du['ci'][1]>.02},'H1':{'status':'不可判' if not ok0 else '支持' if direction=='成立' and magnitude and status2=='成立' and status3=='非劣通过' else '未支持'}}

def run(cfg,m,t,data,strata):
    groups=sorted(strata); one={g:1 for g in groups}; gens=cfg['generators']; unseen=cfg['unseen_generators']; combos=[]
    for a in 'CTN':
        for seed in SEEDS:
            for split,views,gs in [(('test',),VIEWS,gens),(('test',),VIEWS,unseen),(('test','tcs'),('clean',),gens),(('test','tcs'),('clean',),unseen)]:
                for v in views:combos.append((a,seed,split,v,tuple(gs)))
    def calc(counts):return {key:rates(m,data,t,*key[:2],key[2],key[3],key[4],counts) for key in combos}
    point=calc(one)
    def val(p,a,s,splits,v,gs):return p[(a,s,tuple(splits),v,tuple(gs))]['ber']
    def diff(p,which):
        splits=('test','tcs') if which in ('g3','du') else ('test',); gs=gens if which=='g3' else unseen
        views=('clean',) if which in ('g3','du') else tuple(f'{f}-hostile' for f in FAMILIES); other='N' if which=='g2' else 'C'
        per=[sum(val(p,'T',s,splits,v,gs)-val(p,other,s,splits,v,gs) for v in views)/len(views) for s in SEEDS]
        return sum(per)/3,per
    # Aggregate group counts per category once; matrix multiplication gives the same rates.
    indexed={g:i for i,g in enumerate(groups)}; cats=[]; num=[]; den=[]
    for key in combos:
        a,seed,splits,v,gs=key
        if not ((splits==('test',) and v in ('clean',*(f'{f}-hostile' for f in FAMILIES))) or (splits==('test','tcs') and v=='clean')):continue
        for cat in ('real',*gs):
            n=np.zeros(len(groups),dtype=np.int32);d=np.zeros(len(groups),dtype=np.int32)
            for split in splits:
                for i,x in m[split].items():
                    if ('real' if x['label']==0 else x['generator'])!=cat:continue
                    j=indexed[x['group']]; pred=data[(a,seed,split,i,v)]>t[(a,seed)];d[j]+=1;n[j]+=int(pred if x['label']==0 else not pred)
            cats.append((key,cat));num.append(n);den.append(d)
    # Union errors use the identical group draws as the main comparisons.
    for a in 'CTN':
        for seed in SEEDS:
            for kind in ('hostile','neutral'):
                key=(a,seed,('test',),'union-'+kind,tuple(unseen))
                for cat in ('real',*unseen):
                    n=np.zeros(len(groups),dtype=np.int32);d=np.zeros(len(groups),dtype=np.int32)
                    for i,x in m['test'].items():
                        if ('real' if x['label']==0 else x['generator'])!=cat:continue
                        j=indexed[x['group']];d[j]+=1
                        n[j]+=int(any((data[(a,seed,'test',i,f+'-'+kind)]>t[(a,seed)])!=bool(x['label']) for f in FAMILIES))
                    cats.append((key,cat));num.append(n);den.append(d)
    num=np.array(num,dtype=np.float64).T;den=np.array(den,dtype=np.float64).T
    def union_values(b):
        return {a:{kind:sum(b[(a,seed,('test',),'union-'+kind,tuple(unseen))] for seed in SEEDS)/3 for kind in ('hostile','neutral')} for a in 'CTN'}
    point_n=num.sum(axis=0);point_d=den.sum(axis=0);point_parts={}
    for j,(key,cat) in enumerate(cats):point_parts.setdefault(key,[]).append(point_n[j]/point_d[j])
    point_ber={key:(x[0]+sum(x[1:])/len(x[1:]))/2 for key,x in point_parts.items()}
    union_point=union_values(point_ber);union_dist={a:{kind:[] for kind in ('hostile','neutral','difference')} for a in 'CTN'}
    dist={k:[] for k in ('g1','g2','g3','du')}
    interval_dist={}
    main_groups={x['group'] for x in m['test'].values()};main_strata={g:strata[g] for g in main_groups}
    main_iterator=draws(main_strata);combined_iterator=draws(strata)
    main_columns=np.array([key[2]==('test',) for key,cat in cats]);combined_columns=~main_columns
    for start in range(0,10000,100):
        size=min(100,10000-start); matrices=[]
        for iterator in (main_iterator,combined_iterator):
            batch=[next(iterator) for _ in range(size)];w=np.zeros((size,len(groups)),dtype=np.float64)
            for i,c in enumerate(batch):
                for g,count in c.items():w[i,indexed[g]]=count
            matrices.append(w)
        n=np.zeros((size,len(cats)));d=np.zeros_like(n)
        for w,mask in zip(matrices,(main_columns,combined_columns)):
            n[:,mask]=w@num[:,mask];d[:,mask]=w@den[:,mask]
        if np.any(d==0):raise ValueError('bootstrap has zero denominator')
        ratios=n/d; bp={}
        for j,(key,cat) in enumerate(cats):bp.setdefault(key,[]).append(ratios[:,j])
        b={key:(x[0]+sum(x[1:])/len(x[1:]))/2 for key,x in bp.items()}
        for key,vals in bp.items():
            a,seed,splits,v,gs=key
            if v.startswith('union-') or seed!=SEEDS[0]:continue
            arrays=[bp[(a,s,splits,v,gs)] for s in SEEDS]
            summary={'fpr':sum(x[0] for x in arrays)/3,'ber':sum(b[(a,s,splits,v,gs)] for s in SEEDS)/3}
            summary.update({'fnr:'+g:sum(x[j+1] for x in arrays)/3 for j,g in enumerate(gs)})
            for metric,values in summary.items():interval_dist.setdefault((a,splits,v,gs,metric),[]).extend(values.tolist())
        union_batch=union_values(b)
        for arm,u in union_batch.items():
            for kind in ('hostile','neutral'):union_dist[arm][kind].extend(u[kind].tolist())
            union_dist[arm]['difference'].extend((u['hostile']-u['neutral']).tolist())
        for which in dist:
            splits=('test','tcs') if which in ('g3','du') else ('test',); gs=gens if which=='g3' else unseen; vs=('clean',) if which in ('g3','du') else tuple(f'{f}-hostile' for f in FAMILIES); other='N' if which=='g2' else 'C'
            arr=sum(b[('T',s,splits,v,tuple(gs))]-b[(other,s,splits,v,tuple(gs))] for s in SEEDS for v in vs)/(3*len(vs));dist[which].extend(arr.tolist())
    results={}
    for k in dist:
        estimate,seeds=diff(point,k);results[k]={'estimate':estimate,'seeds':seeds,'ci':np.percentile(dist[k],[2.5,97.5],method='linear').tolist()}
    g0=[{'arm':a,'seed':s,'domain':'all' if gs is gens else 'unseen',**point[(a,s,('test',),'clean',tuple(gs))]} for a in 'CT' for s in SEEDS for gs in (gens,unseen)]
    averages=[]
    for a in 'CTN':
        for splits,views,gs in [(('test',),VIEWS,gens),(('test',),VIEWS,unseen),(('test','tcs'),('clean',),gens),(('test','tcs'),('clean',),unseen)]:
            for v in views:
                rs=[point[(a,seed,splits,v,tuple(gs))] for seed in SEEDS]
                averages.append({'arm':a,'splits':splits,'view':v,'generators':gs,'fpr':sum(r['fpr'] for r in rs)/3,'fnr':{g:sum(r['fnr'][g] for r in rs)/3 for g in gs},'ber':sum(r['ber'] for r in rs)/3,'predicted_generated':sum(r['predicted_generated'] for r in rs)/3})
    details=[{'arm':k[0],'seed':k[1],'splits':k[2],'view':k[3],'generators':k[4],**v} for k,v in point.items()]
    return {'comparisons':results,'gates':gates(g0,results['g1'],results['g2'],results['g3'],results['du']),'g0_components':g0,'per_seed':details,'seed_mean':averages,'intervals':[{'arm':a,'splits':splits,'view':v,'generators':gs,'metric':metric,'ci':np.percentile(values,[2.5,97.5],method='linear').tolist()} for (a,splits,v,gs,metric),values in interval_dist.items()],'union':{a:{kind:{'estimate':(union_point[a][kind] if kind!='difference' else union_point[a]['hostile']-union_point[a]['neutral']),'ci':np.percentile(union_dist[a][kind],[2.5,97.5],method='linear').tolist()} for kind in ('hostile','neutral','difference')} for a in 'CTN'},'bootstrap':{'repetitions':10000,'seed':20261111,'group_count':len(groups),'main_test_group_count':len(main_groups),'rng_domains':'Each domain independently starts PCG64(20261111): main test for G1/G2 and union; test+TCS for G3/du','main_test_stratum_counts':{s:list(main_strata.values()).count(s) for s in sorted(set(main_strata.values()))},'stratum_counts':{s:list(strata.values()).count(s) for s in sorted(set(strata.values()))}}} 

def main():
    p=argparse.ArgumentParser();p.add_argument('config',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    cfg,m,t,data,strata=load(a.config.resolve());out=run(cfg,m,t,data,strata)
    from descriptive import describe
    out['exploratory']=describe(cfg,m,t,data)
    from auxiliary import describe_aux
    out['auxiliary']=describe_aux(cfg,a.config.resolve().parent,m,data,t,strata)
    a.out.mkdir(parents=True,exist_ok=True)
    for name in ('analysis.json','report.md'):
        if (a.out/name).exists():raise FileExistsError(a.out/name)
    (a.out/'analysis.json').write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    lines=['# 主实验分析报告','', '仅为程序计算结果；须独立复算与审查。数值为比例，区间为组 bootstrap 百分位 95%。','',f"判据：{json.dumps(out['gates'],ensure_ascii=False)}",'']
    for k,v in out['comparisons'].items():lines.append(f"- {k}: 差值 {v['estimate']:.6f}，95% CI [{v['ci'][0]:.6f}, {v['ci'][1]:.6f}]；逐种子 {v['seeds']}")
    lines+=['','## G0 逐种子主测试 clean','', '|臂|种子|域|FPR|各生成器 FNR|BER|判生成比例|','|---|---:|---|---:|---|---:|---:|']
    for x in out['g0_components']:lines.append(f"|{x['arm']}|{x['seed']}|{x['domain']}|{x['fpr']:.4f}|{json.dumps(x['fnr'],ensure_ascii=False)}|{x['ber']:.4f}|{x['predicted_generated']:.4f}|")
    lines+=['','## 探索性描述','', '同数三视图错误并集：主 test D_u，三种子先各算再平均；区间为配对组重抽样。']
    for arm,values in out['union'].items():
        lines.append(f"- {arm}: hostile {values['hostile']['estimate']:.4f}，neutral {values['neutral']['estimate']:.4f}，差 {values['difference']['estimate']:.4f}，差的 95% CI {values['difference']['ci']}。")
    lines+=['','AUROC、τ=0、各族/生成器/来源、H2、辅助管线与逐种子详细率见 analysis.json；这些均为未校正的探索性描述。G3 与补充的 clean D_u 使用主测试 clean ∪ TCS；G0–G2 仅使用主测试。', '','bootstrap 区间仅条件于三个已训练模型和指定生成器。结果须由新上下文独立复算、审查后登记。']
    (a.out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()

