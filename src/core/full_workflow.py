"""Execute the frozen full migration in explicit stages under shared flock."""
import argparse,csv,json,os,subprocess,sys
from pathlib import Path
from workflow import SEEDS, cmd, ref, save, approved
from tn_workflow import TNWorkflow
from heldout_workflow import TestWorkflow
from score_helpers import sha,load_json
from lock_v06 import create,open_lock
from c_migration_check import check_registration

HERE=Path(__file__).resolve().parent
FROZEN={'test':'fd835993e557b0532bcdd9049a078206fffcef9a26bb6560455d0b181dce5669','tcs':'2f6de7731ac9098a593c7e6b0feea9284b5a642f6fc20b5cbc3592f8f3bca237','val':'3997f8ac409d9d756da80fdadeffcccbafdd9bd2d37e19a517d6ee623542bb34','subsets':'5a3c44715dc6764b3b2e38893c867e10c4ba75274b0f087f4ef5d9b7e9d201d7','groups':'1bf966500b102d3c3505db08fbf89715554e484ca3da5d9888367350e3a582ee'}

SPLIT_COUNTS={'test':2500,'tcs':4000}
V05_STABLE='aa7b032af2d17d87cdb88375a465c09dc4b3b28f5797f83ecb9dd17d8d9f47df'
V05_PACKAGE='7f00063666a8621965d29af8fb0b6a2e179d554efbf6d23fc3f43bc612922ce3'
V05_REG='d77edcc2161cd8f5d5e5fdd74baddc1ff310746e1a90e8c49e9389e7753e6bc3'
V05_DECISION='1ebafe9e4a7adb0f67c88234ae0e7eded246e7ba831b2313e2098084e7434d6f'

def call(name,*args):
 if name in ('full_checks.py','cpu_checks.py'): subprocess.run(cmd('render_entry.py',name,*args),check=True)
 else: subprocess.run(cmd(name,*args),check=True)
def ref_local(path): return ref(path)
class Full(TNWorkflow):
 def __init__(self,c):
  c=dict(c)
  if 'metadata_dir' in c:
   md=Path(c['metadata_dir']); c['manifests']={'val':ref(HERE/'manifest-val.jsonl'),'test':ref(md/'manifest-test.jsonl'),'tcs':ref(md/'manifest-tcs.jsonl')}; c['groups']=ref(md/'groups.json'); c['subsets']=ref(md/'subsets.json')
  if 'c_gate_config' in c:
   old=load_json(c['c_gate_config']); registration=load_json(c['c_registration']);gate=load_json(registration['gate']['path']); models=[]
   if gate.get('configuration_sha256')!=sha(c['c_gate_config']) or old.get('batch_size')!=16:raise ValueError('Original C gate configuration mismatch')
   for seed in SEEDS:
    item=old['seeds'][str(seed)];receipt=load_json(item['train_receipt']['path']);logs=[x for x in receipt['outputs'] if Path(x['path']).name=='train-log.jsonl']
    if len(logs)!=1:raise ValueError('Original C train log missing')
    models.append({'arm':'C','seed':seed,'tau':gate['seeds'][str(seed)]['threshold'],'weights':item['weights'],'training_log':logs[0],'val_predictions':item['prediction'],'sidecar':item['sidecar'],'replay':item['replay'],'train_receipt':item['train_receipt'],'score_receipt':item['score_receipt'],'replay_receipt':item['replay_receipt']})
   c['c_models']=models;c['c_gate']=registration['gate']['path'];c['c_review']=registration['review']['path'];c['c_recalculation']=registration['recalculation']['path'];first=models[0]
   c['c_weights']=first['weights']['path'];c['c_train_receipt']=first['train_receipt']['path'];c['c_original_val']=str(Path(first['val_predictions']['path']).parent)
  c.setdefault('c_provenance',str(Path(c['work_dir'])/'c-provenance.json'));c.setdefault('c_migration',str(Path(c['work_dir'])/'c-migration.json'))
  super().__init__(c)
  self.lock=self.w/'locks.json'; self.aux=self.w/'aux-val.json';self.erase_fp=self.w/'erase-fingerprint.json';self.erase_probe=self.w/'erase-probe.json';self.assets_reg=self.w/'assets-registration.json'
 def prep_main(self,c_hash):
  check_registration(self.c['c_registration'],c_hash)
  old=load_json(self.c['old_fingerprint'])
  if old.get('stable_sha256')!=V05_STABLE or sha(Path(self.c['old_package'])/'package-manifest.json')!=V05_PACKAGE or self.c['v05_registration_sha256']!=V05_REG or sha(self.c['v05_registration'])!=V05_REG or self.c['v05_decision_sha256']!=V05_DECISION: raise ValueError('Original C v05 registration identity mismatch')
  self.w.mkdir(parents=True,exist_ok=False)
  for path in (self.c['model'],self.c['fonts'],self.c['data_root']):
   if not any(Path(path).resolve().is_relative_to(Path(x).resolve()) for x in self.c['asset_roots']):raise ValueError('Asset outside scanned roots')
  for name in ('val','test','tcs'):
   if self.c['manifests'][name]['sha256']!=FROZEN[name] or sha(self.c['manifests'][name]['path'])!=FROZEN[name]:raise ValueError('Frozen manifest mismatch')
  for name in ('groups','subsets'):
   if self.c[name]['sha256']!=FROZEN[name] or sha(self.c[name]['path'])!=FROZEN[name]:raise ValueError('Frozen metadata mismatch')
  from stage import reject_heldout
  reject_heldout(self.c['asset_roots']);call('verify-package.py');call('preflight.py',*self.base(),'--hash-images')
  call('cpu_checks.py','--model',self.c['model'],'--data-root',self.c['data_root'],'--out',self.w/'cpu-check.json')
  call('full_checks.py','--data-root',self.c['data_root'],'--fonts',self.c['fonts'],'--reference',HERE/'reference-full.json','--out',self.w/'full-check.json')
  call('fingerprint.py','--model',self.c['model'],'--fonts',self.c['fonts'],'--out',self.fp)
  evidence=[self.c['c_registration'],self.c['c_gate'],self.c['c_review'],self.c['c_recalculation']]
  import c_provenance
  c_provenance.record(self.c['old_fingerprint'],self.fp,self.c['old_package'],HERE,evidence,self.c['c_provenance'])
  if not load_json(self.c['c_provenance'])['non_package_stable_fields_equal']:raise ValueError('C environment changed')
  from strata_builder import derive
  from analysis import manifest
  manifests={s:manifest(Path(self.c['manifests'][s]['path']),s) for s in ('test','tcs')}
  save(self.w/'strata.json',derive(self.c['groups']['path'],manifests))
  subsets=load_json(self.c['subsets']['path'])
  for split,key in (('val','P_val_400'),('test','P600')):
   ids=set(sum(subsets[key].values(),[])); source=Path(self.c['manifests'][split]['path'])
   rows=[x for x in source.read_text(encoding='utf8').splitlines() if json.loads(x)['id'] in ids]
   if len(rows)!=len(ids):raise ValueError('P subset identities mismatch')
   with (self.w/('p-'+split+'.jsonl')).open('x',encoding='utf8') as f:f.write('\n'.join(rows)+'\n')
  if sha(self.c['v05_decision'])!=self.c['v05_decision_sha256']:raise ValueError('Original batch decision hash mismatch')
  decision=load_json(self.c['v05_decision']);
  if decision['batch_star']!=16:raise ValueError('Frozen direct batch mismatch')
  decision['v05_source_sha256']=self.c['v05_decision_sha256'];save(self.decision,decision)
  save(self.reg,{'scope':'main-ready','heldout_bytes':'pending','clarification_sha256':'e824fa046182f93c1d2c31ceaa91ea4df7d2f1d9247341c755f3a04853e0c787','base_plan_sha256':'033649c166fc624c6f500b743f7f38cb6ed7709e7f0b602040a9b1f3cb7d636d','stable_fingerprint_sha256':load_json(self.fp)['stable_sha256'],'package_sha256':sha(HERE/'package-manifest.json'),'v05_registration_sha256':self.c['v05_registration_sha256'],'c_registration_sha256':c_hash,'c_provenance_sha256':sha(self.c['c_provenance']),'render_policy':{'name':'Pillow.ImageFont.Layout.BASIC','entry_sha256':sha(HERE/'render_entry.py')}})
  print('Register main-ready:',sha(self.reg),'decision:',sha(self.decision))
 def prep_assets(self,reg_hash):
  from asset_admission import prepare
  prepare(self.c,self.reg,reg_hash,self.assets_reg,SPLIT_COUNTS)
  print('Register assets:',sha(self.assets_reg))
 def tn(self,reg_hash,decision_hash,c_hash): self.run(reg_hash,decision_hash,None,c_hash)
 def stage_aux(self,label,kind,config,outputs,pre=(),erase=False):
  config_path=self.w/(label+'.config.json');save(config_path,config)
  command=[self.c['erase_python'],str(HERE/'erase_guard.py'),'run','--config',self.c['erase_config'],'--registration',str(self.erase_fp),'--aux-config',str(config_path)] if erase else cmd('aux_run.py','--config',config_path)
  rc,receipt=self.stage(kind,label,command,outputs,pre)
  if rc:raise RuntimeError('Stage failed: '+label)
  return receipt
 def common(self,pipe,seed,split,out):
  c={'pipeline':pipe,'seed':seed,'split':split,'data_root':self.c['data_root'] if split=='val' else self.c['image_root'],'fonts':self.c['fonts'],'model':self.c['model'],'out':str(out),'subsets':self.c['subsets']['path']}
  if split=='test': c.update(lock=str(self.lock),registered_sha=self.c['lock_sha256'])
  if pipe!='A0':
   entry=next(x for x in self.c['c_models'] if x['seed']==seed);c.update(weights=entry['weights']['path'],train_receipt=entry['train_receipt']['path'])
  return c
 def aux_one(self,pipe,seed,split,cache=None):
  label=f'aux-{split}-{pipe.lower()}-{seed}'; scores=self.w/(label+'.csv'); observed=self.w/(label+'-observed.csv'); replay=self.w/(label+'-replay.json'); cal=self.w/(label+'-calibration.json')
  c=self.common(pipe,seed,split,scores)
  if cache: c.update(cache=str(cache),cache_sha256=sha(Path(cache)/'manifest.json'))
  cache_receipt=self.w/'stages'/f'erase-{split}.receipt.json' if cache else None
  sr=self.stage_aux(label+'-score','score',{**c,'action':'score'},[scores],[cache_receipt] if cache else ())
  if pipe=='P' and split=='val':
   with scores.open(newline='',encoding='utf8') as f: rows=list(csv.DictReader(f))
   incomplete=sum(r['status']=='P incomplete' for r in rows)
   if incomplete:
    evidence=self.w/(label+'-not-compared.json');save(evidence,{'status':'not_compared','pipeline':'P','reason':'p_calibration_incomplete','incomplete_count':incomplete,'evidence':ref(scores),'score_receipt':ref(sr)})
    return {'status':'not_compared','engineering_evidence':ref(evidence)}
  obs=self.stage_aux(label+'-observed','score',{**c,'action':'score-replay','out':str(observed)},[observed],[sr])
  rr=self.stage_aux(label+'-replay','replay',{'action':'replay','pipeline':pipe,'seed':seed,'scores':str(scores),'observed':str(observed),'out':str(replay)},[replay],[sr,obs])
  if split=='test': return {'scores':ref(scores),'score_receipt':ref(sr),'observed':ref(observed),'observed_receipt':ref(obs),'replay':ref(replay),'replay_receipt':ref(rr)}
  cr=self.stage_aux(label+'-calibration','calibration',{'action':'calibrate','pipeline':pipe,'seed':seed,'scores':str(scores),'replay':str(replay),'out':str(cal)},[cal],[sr,rr])
  return {'seed':seed,'tau':load_json(cal)['threshold'],'val_predictions':ref(scores),'score_receipt':ref(sr),'observed':ref(observed),'observed_receipt':ref(obs),'replay':ref(replay),'replay_receipt':ref(rr),'calibration':ref(cal),'calibration_receipt':ref(cr),'val_manifest_sha256':sha(self.w/'p-val.jsonl') if pipe=='P' else self.c['manifests']['val']['sha256'],'test_manifest_sha256':sha(self.w/'p-test.jsonl') if pipe=='P' else self.c['manifests']['test']['sha256']}
 def aux_val(self,reg_hash,assets_hash):
  from asset_admission import validate_assets
  assets=validate_assets(self.assets_reg,assets_hash,self.reg,reg_hash)
  if assets['erase_config']!=ref(self.c['erase_config']):raise ValueError('Erase configuration is not the registered one')
  from stage import validate_receipt
  for arm in ('t','n'):
   for seed in SEEDS:
    validate_receipt(self.w/'stages'/f'{arm}-{seed}-calibration.receipt.json')
  c=self.c;ep=c['erase_python']; ec=c['erase_config']
  availability=self.w/'erase-availability.json'
  rc,availability_receipt=self.stage('erase-register','erase-register',cmd('erase_setup.py','--python',ep,'--config',ec,'--fingerprint',self.erase_fp,'--out',availability),[availability])
  if rc:raise RuntimeError('Erase environment setup hard failure')
  available=load_json(availability)
  if available['status']=='available':
   rc,probe_receipt=self.stage('erase-probe','erase-probe',[ep,str(HERE/'erase_probe.py'),'--config',ec,'--registration',str(self.erase_fp),'--out',str(self.erase_probe)],[self.erase_probe])
   if rc:raise RuntimeError('Erase probe failed')
   probe=load_json(self.erase_probe)
  else:probe={'ocr':'unavailable','lama':'unavailable'};probe_receipt=None
  a0={'status':'locked','calibrations':[self.aux_one('A0',0,'val')]}; decisions={}
  cache=None;cache_receipt=None
  if probe['ocr']!='available':
   for name in ('E','E0'):
    path=self.w/(name.lower()+'-unavailable.json');save(path,{'status':'not_compared','pipeline':name,'reason':'ocr_unavailable' if available['status']=='available' else 'venv_unavailable','evidence':ref(self.erase_probe if available['status']=='available' else availability)});decisions[name]={'status':'not_compared','engineering_evidence':ref(path)}
  else:
   cache=self.w/'erase-val';cfg=load_json(ec);aux={**self.common('E',SEEDS[0],'val',cache),'action':'cache','ocr_dir':cfg['ocr_dir'],'lama_dir':cfg['lama_dir'],'lama_source':cfg['lama_source'],'use_lama':probe['lama']=='available'}
   cache_receipt=self.stage_aux('erase-val','cache',aux,[cache/'manifest.json'],erase=True)
   for name in ('E','E0'):
    if name=='E' and probe['lama']!='available':
     path=self.w/'e-unavailable.json';save(path,{'status':'not_compared','pipeline':'E','reason':'lama_unavailable','evidence':ref(self.erase_probe)});decisions[name]={'status':'not_compared','engineering_evidence':ref(path)}
    else:decisions[name]={'status':'locked','calibrations':[self.aux_one(name,s,'val',cache) for s in SEEDS]}
  p=self.aux_one('P',SEEDS[0],'val');decisions['P']=p if p.get('status')=='not_compared' else {'status':'locked','calibrations':[p]}
  save(self.aux,{'a0':a0,'pipelines':decisions,'erase_fingerprint':ref(self.erase_fp) if available['status']=='available' else None,'erase_probe':ref(self.erase_probe) if available['status']=='available' else None,'erase_availability':ref(availability),'erase_availability_receipt':ref(availability_receipt),'erase_probe_receipt':ref(probe_receipt) if probe_receipt else None,'erase_val_cache':ref(cache/'manifest.json') if cache else None,'erase_val_cache_receipt':ref(cache_receipt) if cache_receipt else None,'erase_config':ref(ec),'cache_spec':load_json(ec)['cache_config']})
 def model_entries(self):
  models=list(self.c['c_models'])
  for arm in ('T','N'):
   for seed in SEEDS:
    label=f'{arm.lower()}-{seed}';train=self.w/(label+'-train');val=self.w/(label+'-val');stages=self.w/'stages';cal=self.w/(label+'-calibration.json')
    models.append({'arm':arm,'seed':seed,'tau':load_json(cal)['threshold'],'weights':ref(train/'weights.pt'),'training_log':ref(train/'train-log.jsonl'),'val_predictions':ref(val/'scores.csv'),'sidecar':ref(val/'sidecar.json'),'replay':ref(self.w/(label+'-replay.json')),'calibration':ref(cal),'train_receipt':ref(stages/(label+'-train.receipt.json')),'score_receipt':ref(stages/(label+'-val.receipt.json')),'replay_receipt':ref(stages/(label+'-replay.receipt.json')),'calibration_receipt':ref(stages/(label+'-calibration.receipt.json'))})
  return models
 def lock_it(self,reg_hash,assets_hash):
  from asset_admission import validate_assets
  assets=validate_assets(self.assets_reg,assets_hash,self.reg,reg_hash)
  if assets['erase_config']!=ref(self.c['erase_config']):raise ValueError('Erase configuration is not the registered one')
  aux=load_json(self.aux);man=self.c['manifests']; modules={n:ref(HERE/n) for n in ('bootstrap.py','metrics.py','descriptive.py','auxiliary.py','strata_builder.py')}
  c={'protocol':ref(HERE/'protocol.md'),'amendment':ref(HERE/'amendment-01.md'),'plan':ref(HERE/'plan-v02.md'),'run_id':'typo-defense-v01','calibration_split':'val','calibration_view':'clean','batch_size':16,'tail':'actual_length_no_padding','manifests':man,'manifest_sha256':{k:v['sha256'] for k,v in man.items()},'subsets':self.c['subsets'],'groups':self.c['groups'],'groups_sha256':self.c['groups']['sha256'],'strata':ref(self.w/'strata.json'),'strata_sha256':sha(self.w/'strata.json'),'analysis_spec':ref(HERE/'analysis-spec.json'),'analysis_spec_sha256':sha(HERE/'analysis-spec.json'),'analysis_code':ref(HERE/'analysis.py'),'analysis_code_sha256':sha(HERE/'analysis.py'),'analysis_modules':modules,'analysis_modules_sha256':{k:v['sha256'] for k,v in modules.items()},'package_manifest':ref(HERE/'package-manifest.json'),'fingerprint':ref(self.fp),'c_provenance':ref(self.c['c_provenance']),'c_gate':ref(self.c['c_gate']),'c_review':ref(self.c['c_review']),'c_recalculation':ref(self.c['c_recalculation']),'c_registration':ref(self.c['c_registration']),'c_migration':ref(self.c['c_migration']),'v05_registration':ref(self.c['v05_registration']),'v06_registration':ref(self.reg),'assets_registration':ref(self.assets_reg),'clarification':ref(HERE/'execution-clarification-v01.md'),'generators':self.c['generators'],'unseen_generators':self.c['unseen_generators'],'models':self.model_entries(),'aux_manifests':{'P_val':ref(self.w/'p-val.jsonl'),'P_test':ref(self.w/'p-test.jsonl')},**aux}
  print('Register lock:',create(c,self.lock))
 def main_test(self,reg_hash,lock_hash):TestWorkflow(self.c).run_test(self.lock,lock_hash,self.c['image_root'],reg_hash)
 def aux_test(self,reg_hash,lock_hash):
  from stage import validate_receipt
  for split in ('test','tcs'):
   for arm in 'ctn':
    for seed in SEEDS:validate_receipt(self.w/'stages'/f'{split}-{arm}-{seed}-replay.receipt.json')
  approved(self.reg,reg_hash);lock=open_lock(self.lock,lock_hash);self.c['lock_sha256']=lock_hash;dec=lock['pipelines']; results=[]
  results.append(('A0',0,self.aux_one('A0',0,'test')))
  cache=None
  if any(dec[n]['status']=='locked' for n in ('E','E0')):
   cache=self.w/'erase-test';cfg=load_json(self.c['erase_config']);probe=load_json(self.erase_probe);cache_pipeline='E' if dec['E']['status']=='locked' else 'E0';aux={**self.common(cache_pipeline,SEEDS[0],'test',cache),'action':'cache','ocr_dir':cfg['ocr_dir'],'lama_dir':cfg['lama_dir'],'lama_source':cfg['lama_source'],'use_lama':probe['lama']=='available'}
   self.stage_aux('erase-test','cache',aux,[cache/'manifest.json'],erase=True)
  for pipe in ('E','E0','P'):
   if dec[pipe]['status']=='locked':
    for e in dec[pipe]['calibrations']:results.append((pipe,e['seed'],self.aux_one(pipe,e['seed'],'test',cache if pipe in ('E','E0') else None)))
  save(self.w/'aux-test.json',results)
 def analysis(self,reg_hash,lock_hash):
  approved(self.reg,reg_hash); lock=open_lock(self.lock,lock_hash);direct=[]
  from stage import validate_receipt
  for split in ('test','tcs'):
   for arm in 'CTN':
    for seed in SEEDS:
     label=f'{split}-{arm.lower()}-{seed}';score_path=self.w/label/'scores.csv'; replay_path=self.w/(label+'-replay.json')
     validate_receipt(self.w/'stages'/(label+'.receipt.json'));validate_receipt(self.w/'stages'/(label+'-replay.receipt.json'))
     rep=load_json(replay_path)
     if rep['status']!='pass' or rep['scores_sha256']!=sha(score_path) or rep['lock_sha256']!=lock_hash:raise ValueError('Direct replay evidence mismatch')
     direct.append({'arm':arm,'seed':seed,'split':split,**ref(score_path)})
  aux=[]
  for pipe,seed,result in load_json(self.w/'aux-test.json'):
   for k in ('score_receipt','observed_receipt','replay_receipt'): validate_receipt(result[k]['path'])
   replay=load_json(result['replay']['path'])
   if replay['status']!='pass' or replay['prediction_sha256']!=result['scores']['sha256']: raise ValueError('Auxiliary replay evidence mismatch')
   aux.append({'name':pipe,'seed':seed,'val_manifest':ref(self.w/'p-val.jsonl') if pipe=='P' else self.c['manifests']['val'],'test_manifest':ref(self.w/'p-test.jsonl') if pipe=='P' else self.c['manifests']['test'],'predictions':result['scores']})
  config={'generators':self.c['generators'],'unseen_generators':self.c['unseen_generators'],'manifests':self.c['manifests'],'groups':self.c['groups'],'strata':ref(self.w/'strata.json'),'lock':ref(self.lock),'predictions':direct,'auxiliary':aux};path=self.w/'analysis-config.json';save(path,config)
  rc,_=self.stage('analysis','analysis',cmd('analysis.py',path,'--out',self.w/'analysis'),[self.w/'analysis'/'analysis.json',self.w/'analysis'/'report.md'])
  if rc:raise RuntimeError('Analysis failed')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare-main','prepare-assets','equiv','tn','aux-val','lock','test-main','test-aux','analysis'));p.add_argument('config');p.add_argument('--registration-sha256');p.add_argument('--decision-sha256');p.add_argument('--c-registration-sha256');p.add_argument('--lock-sha256');p.add_argument('--assets-sha256');a=p.parse_args()
 if os.environ.get('GPU_WORKFLOW_LOCKED')!='1':raise ValueError('Use run-full.sh shared flock')
 w=Full(load_json(a.config))
 if a.action=='prepare-main':w.prep_main(a.c_registration_sha256)
 elif a.action=='prepare-assets':w.prep_assets(a.registration_sha256)
 elif a.action=='equiv':
  from asset_admission import validate_main
  validate_main(w.reg,a.registration_sha256);w.ensure_migration(a.c_registration_sha256)
 elif a.action=='tn':w.tn(a.registration_sha256,a.decision_sha256,a.c_registration_sha256)
 elif a.action=='aux-val':w.aux_val(a.registration_sha256,a.assets_sha256)
 elif a.action=='lock':w.lock_it(a.registration_sha256,a.assets_sha256)
 elif a.action=='test-main':w.main_test(a.registration_sha256,a.lock_sha256)
 elif a.action=='test-aux':w.aux_test(a.registration_sha256,a.lock_sha256)
 else:w.analysis(a.registration_sha256,a.lock_sha256)
if __name__=='__main__':main()
