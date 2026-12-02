import json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import lock_v06 as lv
from score_helpers import sha
from workflow import SEEDS
class LockChain(unittest.TestCase):
 def test_atomic_lock_and_missing_model(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)
   def put(name,obj):
    f=p/name;f.write_text(json.dumps(obj));return {'path':str(f),'sha256':sha(f)}
   ids=[str(i) for i in range(1000)];vf=p/'val';vf.write_text(''.join(json.dumps({'id':x,'label':i%2,'split':'val'})+'\n' for i,x in enumerate(ids)))
   def ref(f):return {'path':str(f),'sha256':sha(f)}
   val=ref(vf); test=put('tm',{'id':'test0'}); tcs=put('tcs',{}); group=put('groups',{}); subsets=put('subsets',{'P_val_400':{'val_real':ids[:200],'val_fake':ids[200:400]},'P600':{'real':['test0']}}); pv=p/'pv';pv.write_text(''.join(json.dumps({'id':x,'label':i%2,'split':'val'})+'\n' for i,x in enumerate(ids[:400])));pt=p/'pt';pt.write_text(json.dumps({'id':'test0'})+'\n'); strata=put('strata',{}); spec=put('spec',{}); code=put('code',{}); pm=put('pm',{}); fp=put('fp',{});
   mods={x:put(x,{}) for x in ('bootstrap.py','metrics.py','descriptive.py','auxiliary.py','strata_builder.py')}
   prov=put('prov',{'non_package_stable_fields_equal':True,'v05_fingerprint':{'stable_sha256':'old','package_sha256':'oldpkg'},'candidate_fingerprint':{'sha256':fp['sha256'],'stable_sha256':'new','package_sha256':pm['sha256']}}); v05reg=put('v05reg',{});v06reg=put('v06reg',{'stable_fingerprint_sha256':'new','package_sha256':pm['sha256'],'scope':'main-ready','heldout_bytes':'pending','base_plan_sha256':'033649c166fc624c6f500b743f7f38cb6ed7709e7f0b602040a9b1f3cb7d636d','clarification_sha256':'e824fa046182f93c1d2c31ceaa91ea4df7d2f1d9247341c755f3a04853e0c787'})
   gate=put('gate',{'status':'pass'}); review=put('review',{'status':'pass','gate_sha256':gate['sha256']}); recalc=put('recalc',{'status':'pass','gate_sha256':gate['sha256']}); reg=put('reg',{'status':'pass','gate_sha256':gate['sha256'],'gate':gate,'review':review,'recalculation':recalc})
   models=[]
   for arm in 'CTN':
    for seed in SEEDS:
     m={'arm':arm,'seed':seed}
     for key in ('weights','training_log','val_predictions','sidecar'):m[key]=put(arm+str(seed)+key,{})
     models.append(m)
   first=models[0]; migration=put('migration',{'status':'pass','c_registration_sha256':reg['sha256'],'provenance_sha256':prov['sha256'],'candidate_fingerprint_sha256':fp['sha256'],'first_count':16,'tail_count':8,'weights_sha256':first['weights']['sha256'],'original_scores_sha256':first['val_predictions']['sha256'],'original_sidecar_sha256':first['sidecar']['sha256']})
   av=put('erase-availability',{'status':'unavailable'});avreceipt=put('erase-av-receipt',{'status':'ok','exit_code':0,'stage':'erase-register','outputs':[av]})
   c={'protocol':ref(Path(lv.__file__).with_name('protocol.md')),'amendment':ref(Path(lv.__file__).with_name('amendment-01.md')),'plan':ref(Path(lv.__file__).with_name('plan-v02.md')),'run_id':lv.RUN,'calibration_split':'val','calibration_view':'clean','batch_size':16,'tail':'actual_length_no_padding','manifests':{'val':val,'test':test,'tcs':tcs},'manifest_sha256':{'val':val['sha256'],'test':test['sha256'],'tcs':tcs['sha256']},'strata':strata,'strata_sha256':strata['sha256'],'analysis_spec':spec,'analysis_spec_sha256':spec['sha256'],'analysis_code':code,'analysis_code_sha256':code['sha256'],'analysis_modules':mods,'analysis_modules_sha256':{x:r['sha256'] for x,r in mods.items()},'subsets':subsets,'aux_manifests':{'P_val':ref(pv),'P_test':ref(pt)},'groups':group,'groups_sha256':group['sha256'],'erase_config':put('erase-config',{'cache_config':{'x':1}}),'erase_availability':av,'erase_availability_receipt':avreceipt,'erase_probe_receipt':None,'erase_val_cache':None,'erase_val_cache_receipt':None,'erase_fingerprint':None,'erase_probe':None,'cache_spec':{'x':1},'package_manifest':pm,'fingerprint':fp,'v05_registration':v05reg,'v06_registration':v06reg,'c_provenance':prov,'c_gate':gate,'c_review':review,'c_recalculation':recalc,'c_registration':reg,'c_migration':migration,'generators':['sd','a','b'],'unseen_generators':['a','b'],'models':models,'a0':{'status':'locked','calibrations':[]},'pipelines':{n:{'status':'not_compared','engineering_evidence':put(n+'-ev',{'status':'not_compared','pipeline':n,'reason':'venv_unavailable','evidence':ref(p/'erase-availability')})} if n in ('E','E0') else {'status':'locked','calibrations':[]} for n in ('P','E','E0')}}
   c['clarification']=ref(Path(lv.__file__).with_name('execution-clarification-v01.md'))
   c['assets_registration']=put('assetsreg',{'scope':'assets-ready','heldout_bytes':'verified','main_registration':v06reg,'clarification_sha256':'e824fa046182f93c1d2c31ceaa91ea4df7d2f1d9247341c755f3a04853e0c787','asset_index_sha256':'3aac0929cfd850446d1495ca000a4a0aafdf67a20f9af361b2b326da04e8d075','runtime_count':77,'runtime_members':{str(i):{} for i in range(77)},'heldout':{'test':{'manifest_sha256':test['sha256']},'tcs':{'manifest_sha256':tcs['sha256']}},'erase_config':c['erase_config']})
   with patch('full_workflow.V05_STABLE','old'),patch('full_workflow.V05_PACKAGE','oldpkg'),patch('full_workflow.V05_REG',v05reg['sha256']),patch('lock_v06.fixed_ids',return_value=ids),patch('lock_v06.check_model'),patch('lock_v06.check_aux'):
    c['models']=models[:-1]
    with self.assertRaisesRegex(ValueError,'Nine'):lv.create(c,p/'bad.json')
    self.assertFalse((p/'bad.json').exists()); c['models']=models
    digest=lv.create(c,p/'locks.json'); self.assertEqual(lv.open_lock(p/'locks.json',digest)['run_id'],lv.RUN)
    with self.assertRaises(FileExistsError):lv.create(c,p/'locks.json')
    (p/'locks.json').write_text('{}')
    with self.assertRaises(PermissionError):lv.open_lock(p/'locks.json',digest)
if __name__=='__main__':unittest.main()
