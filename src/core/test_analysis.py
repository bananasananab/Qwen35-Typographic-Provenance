import csv, hashlib, json, subprocess, sys, tempfile, unittest
from pathlib import Path
import numpy as np
from analysis import SEEDS,VIEWS,load,rates,gates
from bootstrap import draws
from metrics import metrics,select_threshold
from descriptive import auc

HERE=Path(__file__).resolve().parent

def fixture(root):
    def spec(p):return {'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    def js(name,obj):
        p=root/name;p.write_text(json.dumps(obj),encoding='utf8');return spec(p)
    def csvfile(name,rs):
        p=root/name
        with p.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rs[0].keys());w.writeheader();w.writerows(rs)
        return spec(p)
    ms={};groups={}
    for split,categories in [('val',['real','real','g1','g1']),('test',['real','real','s','s','g1','g1','g2','g2']+['real','s','g1','g2']*15),('tcs',['real','real','g1','g1','g2','g2']+['real','g1','g2']*15)]:
        data=[]
        for j,cat in enumerate(categories):
            i=f'{split}{j}';y=int(cat!='real');source=cat if y else 'camera';group=i
            data.append({'id':i,'label':y,'source_group_id':group,'source':source,'generator':cat});
            if split!='val':groups[group]='real-ImageNet' if not y else 'generated-'+cat
        path=root/f'{split}.jsonl';path.write_text(''.join(json.dumps(x)+'\n' for x in data),encoding='utf8');ms[split]=(data,spec(path))
    lock=[];pred=[]
    for a in 'CTN':
        for seed in SEEDS:
            cal=[]
            for x in ms['val'][0]:
                cal.append(dict(image_id=x['id'],label=x['label'],arm=a,seed=seed,split='val',view='clean',pipeline='direct',status='ok',score=1 if x['label'] else -1))
            lock.append({'arm':a,'seed':seed,'tau':0,'val_predictions':csvfile(f'val-{a}-{seed}.csv',cal)})
            for split in ('test','tcs'):
                rs=[]
                for x in ms[split][0]:
                    for view in VIEWS if split=='test' else ('clean',):
                        score=1 if x['label'] else -1
                        if view.endswith('hostile') and a in 'CN':score=-score
                        rs.append(dict(image_id=x['id'],label=x['label'],arm=a,seed=seed,split=split,view=view,pipeline='direct',status='ok',score=score))
                pred.append({'arm':a,'seed':seed,'split':split,**csvfile(f'{split}-{a}-{seed}.csv',rs)})
    group_rows=[]
    for split in ('test','tcs'):
        for x in ms[split][0]:group_rows.append({'id':x['source_group_id'],'split':split,'members':[{'label':x['label'],'generator':x['generator']}]})
    modes={}
    for mode in set(groups.values()):
        main=sum(1 for g in group_rows if g['split']=='test' and groups[g['id']]==mode); tcs=sum(1 for g in group_rows if g['split']=='tcs' and groups[g['id']]==mode)
        modes[mode]={'main_test_groups':main,'tcs_groups':tcs,'combined_groups':main+tcs}
    groups_spec=js('groups.json',{'groups':group_rows,'test_and_tcs_member_mode_strata':modes})
    cfg={'groups':groups_spec,'generators':['s','g1','g2'],'unseen_generators':['g1','g2'],'manifests':{k:v[1] for k,v in ms.items()},'strata':js('strata.json',groups),'lock':js('lock.json',{'generators':['s','g1','g2'],'unseen_generators':['g1','g2'],'calibration_split':'val','calibration_view':'clean','manifest_sha256':{k:v[1]['sha256'] for k,v in ms.items()},'strata_sha256':hashlib.sha256((root/'strata.json').read_bytes()).hexdigest(),'groups_sha256':groups_spec['sha256'],'analysis_spec_sha256':hashlib.sha256((HERE/'analysis-spec.json').read_bytes()).hexdigest(),'analysis_code_sha256':hashlib.sha256((HERE/'analysis.py').read_bytes()).hexdigest(),'analysis_modules_sha256':{n:hashlib.sha256((HERE/n).read_bytes()).hexdigest() for n in ('bootstrap.py','metrics.py','descriptive.py','auxiliary.py','strata_builder.py')},'models':lock}),'predictions':pred}
    js('config.json',cfg)
    return cfg

class TestAnalysis(unittest.TestCase):
    def test_strict_threshold(self):
        self.assertEqual(metrics([0,1],[0,0],0)['ber'],.5)
        self.assertEqual(select_threshold([0,1],[-1,1]),0)
        self.assertEqual(auc([0,1],[0,0]),.5)
    def test_group_draws(self):
        x={'a':'r','b':'r','c':'f','d':'f'}; draw=list(draws(x,2,1))[1]
        self.assertEqual(dict(draw),{'b':2,'c':2})
    def test_group_multiplicity_whole_group(self):
        m={'test':{'r1':{'group':'shared','label':0,'source':'camera','generator':'real'},'r2':{'group':'solo','label':0,'source':'camera','generator':'real'},'a':{'group':'shared','label':1,'source':'x','generator':'g1'},'b':{'group':'b','label':1,'source':'x','generator':'g2'},'c':{'group':'c','label':1,'source':'x','generator':'s'}}}
        seed=SEEDS[0];t={('C',seed):0};scores={'r1':1,'r2':-1,'a':-1,'b':1,'c':1};data={('C',seed,'test',i,'clean'):v for i,v in scores.items()}
        r=rates(m,data,t,'C',seed,('test',),'clean',('s','g1','g2'),{'shared':2,'solo':1,'b':1,'c':1})
        self.assertAlmostEqual(r['fpr'],2/3);self.assertEqual(r['fnr']['g1'],1);self.assertAlmostEqual(r['ber'],.5)
        self.assertEqual(r['counts']['real'],{'errors':2,'total':3});self.assertEqual(r['counts']['g1'],{'errors':2,'total':2})
    def test_gates_boundaries(self):
        good=[{'ber':.35,'predicted_generated':.1},{'ber':.35,'predicted_generated':.9}]
        g1={'estimate':-.1,'ci':[-.2,-.01],'seeds':[-.1]*3}; g2={'ci':[-.1,-.01]};g3={'ci':[0,.02]};du={'ci':[0,.02]}
        self.assertEqual(gates(good,g1,g2,g3,du)['H1']['status'],'支持')
        for name,val in [('g1',{'estimate':-.1,'ci':[-.2,0],'seeds':[-.1]*3}),('g2',{'ci':[-.1,0]}),('g3',{'ci':[0,.020001]})]:
            params=[g1,g2,g3,du];params[['g1','g2','g3'].index(name)]=val
            self.assertEqual(gates(good,*params)['H1']['status'],'未支持')
        self.assertEqual(gates([{'ber':.35001,'predicted_generated':.5}],g1,g2,g3,du)['H1']['status'],'不可判')
        self.assertEqual(gates(good,g1,{'ci':[.01,.1]},g3,du)['G2']['status'],'反向')
        self.assertEqual(gates(good,g1,g2,{'ci':[.021,.1]},du)['G3']['status'],'确认超容差')
    def test_weight_and_a1(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);fixture(root);cfg,m,t,data,strata=load(root/'config.json');ones={g:int(g in {'test0','test1','test2','test3','test4','test5','test6','test7','tcs0','tcs1','tcs2','tcs3','tcs4','tcs5'}) for g in strata}
            # test clean: one of two real errors, all s fake errors, other fakes correct => .5*(.5+1/3)=5/12
            data[('C',SEEDS[0],'test','test0','clean')]=1
            for i in ('test2','test3'):data[('C',SEEDS[0],'test',i,'clean')]=-1
            r=rates(m,data,t,'C',SEEDS[0],('test',),'clean',cfg['generators'],ones)
            self.assertAlmostEqual(r['fpr'],.5);self.assertAlmostEqual(r['ber'],5/12)
            # TCS adds two correct real images, leaves s denominator unchanged.
            merged=rates(m,data,t,'C',SEEDS[0],('test','tcs'),'clean',cfg['generators'],ones)
            self.assertAlmostEqual(merged['fpr'],.25);self.assertAlmostEqual(merged['ber'],(.25+1/3)/2)
    def test_seed_mean_and_union(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=fixture(root)
            entry=next(e for e in cfg['predictions'] if e['arm']=='T' and e['seed']==SEEDS[0] and e['split']=='test')
            f=root/entry['path']
            with f.open(newline='',encoding='utf8') as stream: rows=list(csv.DictReader(stream))
            for row in rows:
                if row['view'].endswith('hostile'):row['score']=str(-float(row['score']))
            with f.open('w',newline='',encoding='utf8') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
            entry['sha256']=hashlib.sha256(f.read_bytes()).hexdigest();(root/'config.json').write_text(json.dumps(cfg),encoding='utf8')
            p=subprocess.run([sys.executable,str(HERE/'analysis.py'),str(root/'config.json'),'--out',str(root/'out')],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr);r=json.loads((root/'out'/'analysis.json').read_text(encoding='utf8'))
            self.assertAlmostEqual(r['comparisons']['g1']['estimate'],-2/3)
            self.assertEqual(r['comparisons']['g1']['seeds'],[0,-1,-1])
            self.assertAlmostEqual(r['union']['T']['hostile']['estimate'],1/3)
            self.assertEqual(r['union']['T']['neutral']['estimate'],0)
            self.assertAlmostEqual(r['union']['T']['difference']['estimate'],1/3)
            self.assertEqual(r['gates']['G1']['direction'],'未确认')
    def test_lock_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=fixture(root);p=root/cfg['lock']['path'];lock=json.loads(p.read_text());lock['manifest_sha256']['test']='0'*64;p.write_text(json.dumps(lock));cfg['lock']['sha256']=hashlib.sha256(p.read_bytes()).hexdigest();(root/'config.json').write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError,'provenance'):load(root/'config.json')
    def test_optional_aux_a0(self):
        from auxiliary import describe_aux
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=fixture(root);lockpath=root/'lock.json';lock=json.loads(lockpath.read_text())
            def transform(src,dest,split):
                with (root/src).open(newline='',encoding='utf8') as f: rs=list(csv.DictReader(f))
                rs=[r for r in rs if r['view']=='clean']
                for r in rs:r['pipeline']='A0';r['arm']='A0';r['seed']=0
                p=root/dest
                with p.open('w',newline='',encoding='utf8') as f:
                    w=csv.DictWriter(f,fieldnames=rs[0].keys());w.writeheader();w.writerows(rs)
                return {'path':dest,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            cal=transform('val-C-20261111.csv','aux-val.csv','val');test=transform('test-C-20261111.csv','aux-test.csv','test')
            lock['a0']={'status':'locked','calibrations':[{'seed':0,'tau':0,'val_predictions':cal,'val_manifest_sha256':cfg['manifests']['val']['sha256'],'test_manifest_sha256':cfg['manifests']['test']['sha256']}]};lock['pipelines']={n:{'status':'not_compared'} for n in ('P','E','E0')}
            lockpath.write_text(json.dumps(lock));cfg['lock']['sha256']=hashlib.sha256(lockpath.read_bytes()).hexdigest()
            cfg['auxiliary']=[{'name':'A0','seed':0,'val_manifest':cfg['manifests']['val'],'test_manifest':cfg['manifests']['test'],'predictions':test}]
            (root/'config.json').write_text(json.dumps(cfg));c,m,t,data,strata=load(root/'config.json');aux=describe_aux(c,root,m,data,t)
            self.assertEqual(aux['comparisons'][0]['rates']['clean']['ber'],0)
            p=root/'aux-test.csv';lines=p.read_text().splitlines();p.write_text('\n'.join(lines[:-1])+'\n');test['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError,'incomplete auxiliary'):describe_aux(cfg,root,m,data,t)
    def test_aux_p_bootstrap_and_incomplete(self):
        from auxiliary import describe_aux
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=fixture(root);lp=root/'lock.json';lock=json.loads(lp.read_text())
            def make(src,dst):
                with (root/src).open(newline='',encoding='utf8') as f: rows=list(csv.DictReader(f))
                for r in rows:r['pipeline']='P'
                p=root/dst
                with p.open('w',newline='',encoding='utf8') as f:
                    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
                return {'path':dst,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            cal=make('val-C-20261111.csv','p-val.csv');test=make('test-C-20261111.csv','p-test.csv')
            lock['a0']={'status':'not_compared'};lock['pipelines']={n:{'status':'not_compared'} for n in ('P','E','E0')};lock['pipelines']['P']={'status':'locked','calibrations':[{'seed':SEEDS[0],'tau':0,'val_predictions':cal,'val_manifest_sha256':cfg['manifests']['val']['sha256'],'test_manifest_sha256':cfg['manifests']['test']['sha256']}]}
            lp.write_text(json.dumps(lock));cfg['lock']['sha256']=hashlib.sha256(lp.read_bytes()).hexdigest();cfg['auxiliary']=[{'name':'P','seed':SEEDS[0],'val_manifest':cfg['manifests']['val'],'test_manifest':cfg['manifests']['test'],'predictions':test}]
            (root/'config.json').write_text(json.dumps(cfg));c,m,t,data,strata=load(root/'config.json');out=describe_aux(c,root,m,data,t,strata)
            self.assertEqual(len(out['hostile_comparison_intervals']),2)
            interval=next(x for x in out['hostile_comparison_intervals'] if x['reference']=='T');self.assertEqual(interval['ci'],[-1,-1])
            p=root/'p-test.csv'
            with p.open(newline='',encoding='utf8') as f: rs=list(csv.DictReader(f))
            rs[0]['status']='P incomplete';rs[0]['score']=''
            with p.open('w',newline='',encoding='utf8') as f:
                w=csv.DictWriter(f,fieldnames=rs[0].keys());w.writeheader();w.writerows(rs)
            test['sha256']=hashlib.sha256(p.read_bytes()).hexdigest();out=describe_aux(cfg,root,m,data,t,strata)
            self.assertEqual(out['comparisons'][0]['status'],'未比较');self.assertEqual(out['comparisons'][0]['P_incomplete'],1)
    def test_cli_and_missing_row(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);cfg=fixture(root)
            p=subprocess.run([sys.executable,str(HERE/'analysis.py'),str(root/'config.json'),'--out',str(root/'out')],capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            result=json.loads((root/'out'/'analysis.json').read_text(encoding='utf8'))
            self.assertIn('主实验分析报告',(root/'out'/'report.md').read_text(encoding='utf8'))
            self.assertAlmostEqual(result['comparisons']['g1']['estimate'],-1)
            self.assertEqual(result['bootstrap']['repetitions'],10000)
            self.assertEqual(result['gates']['H1']['status'],'支持')
            entry=cfg['predictions'][0];f=root/entry['path'];lines=f.read_text().splitlines();f.write_text('\n'.join(lines[:-1])+'\n');entry['sha256']=hashlib.sha256(f.read_bytes()).hexdigest();(root/'config.json').write_text(json.dumps(cfg),encoding='utf8')
            with self.assertRaisesRegex(ValueError,'incomplete prediction'):load(root/'config.json')
if __name__=='__main__':unittest.main()
