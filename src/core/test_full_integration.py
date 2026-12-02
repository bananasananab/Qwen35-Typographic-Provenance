"""Synthetic CLI chain; only model/processor and unavailable GPU environment are stubbed."""
import argparse,csv,hashlib,io,json,os,runpy,sys,tempfile,types,unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch
import torch
from PIL import Image
import analysis,asset_admission,aux_run,aux_runtime,c_migration_check,calibrate,erase_cache,full_workflow,heldout_manifest,lock_v06,replay,score,score_a0,score_core,score_test,stage,tn_workflow,render_views,pipeline_p
from fingerprint import stable_hash
from score_helpers import sha,FORMAL_FIELDS
from test_analysis import fixture
from workflow import SEEDS
HERE=Path(__file__).resolve().parent

class FullSynthetic(unittest.TestCase):
 def test_full_cli(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); fx=root/'fixture';fx.mkdir(); base=fixture(fx); work=root/'run';asset=root/'asset';asset.mkdir();images=root/'held';auxroot=root/'aux-assets';fakepkg=root/'index-package';(fakepkg/'third_party/lama').mkdir(parents=True);old=HERE.parent.parent/'package-v05'
   val=[{'id':f'v{i}','label':i%2,'source_group_id':f'vg{i}','source':'train','generator':'g' if i%2 else 'real','split':'val','image_path':'fake'} for i in range(1000)];ids=[r['id'] for r in val]
   valpath=fx/'val-full.jsonl';valpath.write_text(''.join(json.dumps(r)+'\n' for r in val));
   def ref(p):return {'path':str(p.resolve()),'sha256':sha(p)}
   manifests={'val':ref(valpath)}; allrows={};image_bytes={}
   for split in ('test','tcs'):
    orig=fx/base['manifests'][split]['path']; rows=[json.loads(x) for x in orig.read_text().splitlines()]
    for r in rows:
     img=images/(r['id']+'.png');buf=io.BytesIO();Image.new('RGB',(448,448),(r['label']*200,0,0)).save(buf,format='PNG');image_bytes[img]=buf.getvalue();r.update(split=split,image_path='data/typo-defense/images/'+img.name,processed_sha256=hashlib.sha256(buf.getvalue()).hexdigest())
    target=fx/(split+'-full.jsonl');target.write_text(''.join(json.dumps(r)+'\n' for r in rows));manifests[split]=ref(target);allrows[split]=rows
   groups=ref(fx/base['groups']['path']); sub=fx/'subsets.json';p400={'val_real':ids[0:400:2],'val_fake':ids[1:400:2]}; ptest=[r['id'] for r in allrows['test']];sub.write_text(json.dumps({'P_val_400':p400,'P600':{'all':ptest}}));subsets=ref(sub)
   frozen={**{s:manifests[s]['sha256'] for s in manifests},'groups':groups['sha256'],'subsets':subsets['sha256']}
   old_fp=fx/'old-fp.json';oldstable={'package_manifest_sha256':sha(old/'package-manifest.json'),'test_env':'synthetic'};old_fp.write_text(json.dumps({'stable':oldstable,'stable_sha256':stable_hash(oldstable)})); oldhash=stable_hash(oldstable);oldpkg=oldstable['package_manifest_sha256']
   def write_receipt(name,kind,files,prereqs=()):
    p=fx/name;p.write_text(json.dumps({'status':'ok','exit_code':0,'stage':kind,'outputs':[ref(x) for x in files],'prerequisites':[ref(x) for x in prereqs],'fingerprint':{'stable_sha256':oldhash}}));return p
   oldreg=fx/'old-registration.json';oldreg.write_text('{}')
   cmodels=[]; gates={}; cvals={}
   for seed in SEEDS:
    w=fx/f'c-{seed}.pt';torch.save({'arm':'C','seed':seed,'steps':1250,'state':{}},w);log=fx/f'c-{seed}.log';log.write_text(''.join(json.dumps({'step':i+1,'loss':1.,'grad_norm':1.})+'\n' for i in range(1250)))
    pred=fx/f'c-{seed}.csv'; run='typo-defense-c-v01'
    with pred.open('w',newline='',encoding='utf8') as f:
     wr=csv.DictWriter(f,fieldnames=FORMAL_FIELDS);wr.writeheader()
     for i,r in enumerate(val):wr.writerow(dict(run_id=run,arm='C',seed=seed,pipeline='direct',split='val',image_id=r['id'],label=r['label'],view='clean',logit_a=0.,logit_b=float(r['label']),score=float(r['label']),status='ok',batch_index=i//16,batch_len=min(16,1000-i//16*16),position=i%16))
    tr=write_receipt(f'c-{seed}-train.receipt.json','train',[w,log]); side=fx/f'c-{seed}-side.json';side.write_text(json.dumps({'purpose':'formal-val','pipeline':'direct','split':'val','rows':1000,'batch_star':16,'scores_sha256':sha(pred),'prediction_sha256':sha(pred),'arm':'C','seed':seed,'run_id':run,'weights_sha256':sha(w),'training_receipt_sha256':sha(tr),'stable_fingerprint_sha256':oldhash,'package_sha256':oldpkg,'batch_size':16,'registration_sha256':sha(oldreg)}))
    sr=write_receipt(f'c-{seed}-score.receipt.json','score',[pred,side],[tr]);rp=fx/f'c-{seed}-replay.json';rp.write_text(json.dumps({'status':'pass','seed':seed,'run_id':run,'weights_sha256':sha(w),'prediction_sha256':sha(pred),'training_receipt_sha256':sha(tr),'stable_fingerprint_sha256':oldhash,'package_sha256':oldpkg,'batch_size':16,'sidecar_sha256':sha(side),'first_count':16,'tail_count':8}));rr=write_receipt(f'c-{seed}-replay.receipt.json','replay',[rp],[tr,sr])
    gates[str(seed)]={'status':'pass','threshold':.5,'weights_sha256':sha(w),'prediction_sha256':sha(pred)}
    cmodels.append(dict(arm='C',seed=seed,tau=.5,weights=ref(w),training_log=ref(log),val_predictions=ref(pred),sidecar=ref(side),replay=ref(rp),train_receipt=ref(tr),score_receipt=ref(sr),replay_receipt=ref(rr)));cvals[seed]=(w,tr,pred,side)
   gate=fx/'gate.json';gate.write_text(json.dumps({'status':'pass','seeds':gates}));calc=fx/'calc.json';calc.write_text(json.dumps({'status':'pass','gate_sha256':sha(gate)}));review=fx/'review.json';review.write_text(json.dumps({'status':'pass','gate_sha256':sha(gate)}));creg=fx/'creg.json';creg.write_text(json.dumps({'status':'pass','gate_sha256':sha(gate),'gate':ref(gate),'review':ref(review),'recalculation':ref(calc)}));
   valdir=fx/'c-val';valdir.mkdir();w,tr,pred,side=cvals[SEEDS[0]]
   import shutil
   shutil.copyfile(pred,valdir/'scores.csv');shutil.copyfile(side,valdir/'sidecar.json')
   dec=fx/'decision.json';dec.write_text('{"batch_star":16}'); ercfg=fx/'erase-config.json'
   source=fakepkg/'third_party/lama';(source/'fixture.py').write_bytes(b'source');entries={'assets/paddleocr-v5-mobile/model.bin':b'ocr','assets/big-lama/config.yaml':b'lama','third_party/lama/fixture.py':b'source'}
   audit={'bytes':4,'sha256':hashlib.sha256(b'audit').hexdigest()};index={'archive_sha256':'synthetic-archive','members':{name:{'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()} for name,data in entries.items()}};index['members']['aux-assets-manifest.json']=audit;index_path=fakepkg/'aux-source-hashes-v01.json';index_path.write_text(json.dumps(index))
   cfg={'work_dir':str(work),'model':str(asset),'fonts':str(asset),'data_root':str(asset),'asset_roots':[str(asset)],'image_root':str(images),'aux_root':str(auxroot),'old_package':str(old),'old_fingerprint':str(old_fp),'v05_registration':str(oldreg),'v05_registration_sha256':sha(oldreg),'v05_decision':str(dec),'v05_decision_sha256':sha(dec),'c_registration':str(creg),'c_gate':str(gate),'c_review':str(review),'c_recalculation':str(calc),'c_models':cmodels,'c_provenance':str(work/'provenance.json'),'c_migration':str(work/'c-migration.json'),'c_weights':str(w),'c_train_receipt':str(tr),'c_original_val':str(valdir),'manifests':manifests,'groups':groups,'subsets':subsets,'generators':['s','g1','g2'],'unseen_generators':['g1','g2'],'erase_python':'synthetic-erase','erase_config':str(ercfg)}
   config=root/'config.json';config.write_text(json.dumps(cfg))
   class Gate:
    def __init__(self,rows):self.rows=rows
    def open(self,r):
     im=Image.new('RGB',(448,448),(r['label']*200,0,0));return im,__import__('hashlib').sha256(im.tobytes()).hexdigest()
   def evalview(im,row,view):return im,{'family':'','phrase_id':'0'}
   def batch(model,processor,prompt,images,timing=None,*a,**kw):return [(0.,float(im.getpixel((0,0))[0]>0),float(im.getpixel((0,0))[0]>0)) for im in images]
   def iters(rows,views,batchsize,runtime,timing):
    for i,row in enumerate(rows):yield row,'clean',0.,float(row['label']),float(row['label']),i//batchsize,min(batchsize,len(rows)-i//batchsize*batchsize),i%batchsize
   class Eraser:
    def process(self,im):return im.copy(),im.copy(),{'status':'no_boxes','boxes':0,'coordinates':[]}
   def fake_call(name,*args):
    args=list(map(str,args))
    if name=='render_entry.py': name,args=args[0],args[1:]
    if name=='fingerprint.py':
     p=Path(args[args.index('--out')+1]);stable={'package_manifest_sha256':sha(HERE/'package-manifest.json'),'test_env':'synthetic'};p.write_text(json.dumps({'stable':stable,'stable_sha256':stable_hash(stable)}))
    elif name in ('cpu_checks.py','full_checks.py'):
     Path(args[args.index('--out')+1]).write_text('{"status":"pass"}')
   def dispatch(command,check=False,**kwargs):
    command=list(map(str,command));script=Path(command[1]).name; argv=command[2:]
    if script=='render_entry.py':
     import render_entry
     render_entry.activate();script=argv[0];argv=argv[1:]
    try:
     if script=='train.py':
      a=argparse.ArgumentParser();a.add_argument('--arm');a.add_argument('--seed',type=int);a.add_argument('--steps',type=int);a.add_argument('--model');a.add_argument('--data-root');a.add_argument('--fonts');a.add_argument('--out');v=a.parse_args(argv);o=Path(v.out);o.mkdir();torch.save({'arm':v.arm,'seed':v.seed,'steps':1250,'state':{}},o/'weights.pt');(o/'train-log.jsonl').write_text(''.join(json.dumps({'step':i+1,'loss':1.,'grad_norm':1.})+'\n' for i in range(1250)))
     elif script=='erase_setup.py':
      fpfile=Path(argv[argv.index('--fingerprint')+1]);fpfile.write_text(json.dumps({'stable':{'cache_config':{'synthetic':True}}}));Path(argv[argv.index('--out')+1]).write_text(json.dumps({'status':'available','fingerprint_sha256':sha(fpfile)}))
     elif script=='erase_probe.py':Path(argv[argv.index('--out')+1]).write_text('{"ocr":"available","lama":"available"}')
     else:
      if script=='erase_guard.py':script='aux_run.py';argv=['--config',argv[argv.index('--aux-config')+1]]
      with patch.object(sys,'argv',[str(HERE/script),*argv]):
       if script=='score.py':score.main()
       elif script=='replay.py':replay.main()
       elif script=='calibrate.py':calibrate.main()
       elif script=='c_migration_check.py':c_migration_check.main()
       elif script=='score_test.py':score_test.main()
       elif script=='aux_run.py':aux_run.main()
       elif script=='analysis.py':analysis.main()
       else:raise AssertionError(script)
     rc=0
    except BaseException:
     if check:raise
     raise
    return types.SimpleNamespace(returncode=rc)
   def gate_for(split,data_root,lock=None,registered_sha=None):
    return Gate(val) if split=='val' else heldout_manifest.PixelGate(split,lock,registered_sha,data_root)
   def pscore(model,processor,image):
    v=float(image.getpixel((0,0))[0]>0);return {'status':'ok','description_failed':False,'description':'fixture','logit_a':0.,'logit_b':v,'score':v}
   with ExitStack() as stack:
    for target,value in [('full_workflow.FROZEN',frozen),('asset_admission.HERE',fakepkg),('asset_admission.INDEX_SHA',sha(index_path)),('asset_admission.ARCHIVE_SHA','synthetic-archive'),('asset_admission.RUNTIME_COUNT',3),('full_workflow.V05_STABLE',oldhash),('full_workflow.V05_PACKAGE',oldpkg),('full_workflow.V05_REG',sha(oldreg)),('full_workflow.V05_DECISION',sha(dec)),('full_workflow.SPLIT_COUNTS',{'test':len(allrows['test']),'tcs':len(allrows['tcs'])}),('full_workflow.call',fake_call),('stage.verify_package',lambda:None),('stage.fingerprint_check',lambda x:None),('stage.gpu_name',lambda:None),('stage.subprocess.run',dispatch),('score.fixed_ids',lambda:ids),('score.select_rows',lambda a:val),('score.load_runtime',lambda a:(None,None,None)),('score.iter_scores',iters),('replay.fixed_ids',lambda:ids),('calibrate.fixed_ids',lambda:ids),('lock_v06.fixed_ids',lambda:ids),('c_migration_check.fixed_ids',lambda:ids),('score_test.runtime',lambda *a:(None,None,None)),('score_test.eval_view',evalview),('render_views.eval_view',evalview),('aux_run.eval_view',evalview),('aux_run.gate',gate_for),('aux_run.configure_fonts',lambda x:None),('aux_run.subset',lambda rows,selected,required:[r for r in rows if r['id'] in set(selected)]),('aux_run.adapter_runtime',lambda *a:(None,None,None)),('score_a0.load_original',lambda x:(None,None,None)),('score_core.score_batch',batch),('pipeline_p.score_p',pscore),('erase_cache.make_eraser',lambda *a,**k:Eraser())]:stack.enter_context(patch(target,value))
    stack.enter_context(patch.object(render_views.r,'ImageFont',render_views.r.ImageFont))
    stack.enter_context(patch.dict(heldout_manifest.COUNTS,{'test':len(allrows['test']),'tcs':len(allrows['tcs'])}))
    for name in ('reset_peak_memory_stats','synchronize'):stack.enter_context(patch.object(torch.cuda,name,lambda:None))
    for name in ('max_memory_allocated','max_memory_reserved'):stack.enter_context(patch.object(torch.cuda,name,lambda:1))
    stack.enter_context(patch.object(torch.cuda,'get_device_properties',lambda x:types.SimpleNamespace(total_memory=100)))
    stack.enter_context(patch.dict(os.environ,{'GPU_WORKFLOW_LOCKED':'1'}))
    def cli(action,*flags):
     with patch.object(sys,'argv',['full_workflow.py',action,str(config),*flags]):full_workflow.main()
    cli('prepare-main','--c-registration-sha256',sha(creg));reg=sha(work/'registration.json');decision=sha(work/'batch-decision.json')
    mainreg=json.loads((work/'registration.json').read_text());self.assertEqual((mainreg['scope'],mainreg['heldout_bytes']),('main-ready','pending'));self.assertFalse(images.exists());self.assertFalse(auxroot.exists());self.assertFalse(ercfg.exists())
    cli('equiv','--registration-sha256',reg,'--c-registration-sha256',sha(creg));cli('tn','--registration-sha256',reg,'--decision-sha256',decision,'--c-registration-sha256',sha(creg))
    for action in ('aux-val','lock'):
     with self.assertRaises(ValueError):cli(action,'--registration-sha256',reg)
    self.assertFalse((work/'erase-availability.json').exists());self.assertFalse((work/'aux-val.json').exists())
    images.mkdir();[path.write_bytes(data) for path,data in image_bytes.items()]
    for name,data in entries.items():
     if name.startswith('assets/'):
      path=auxroot/Path(name).relative_to('assets');path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
    ercfg.write_text(json.dumps({'cache_config':{'synthetic':True},'ocr_dir':str(auxroot/'paddleocr-v5-mobile'),'lama_dir':str(auxroot/'big-lama'),'lama_source':str(source),'assets':{'ocr':str(auxroot/'paddleocr-v5-mobile'),'lama':str(auxroot/'big-lama'),'lama_source':str(source)}}))
    model_file=auxroot/'paddleocr-v5-mobile'/'model.bin';model_file.write_bytes(b'wrong')
    with self.assertRaises(ValueError):cli('prepare-assets','--registration-sha256',reg)
    self.assertFalse((work/'assets-registration.json').exists());model_file.write_bytes(b'ocr')
    cli('prepare-assets','--registration-sha256',reg);areg=sha(work/'assets-registration.json')
    for action in ('aux-val','lock'):
     with self.assertRaises(ValueError):cli(action,'--registration-sha256',reg)
     with self.assertRaises(ValueError):cli(action,'--registration-sha256',reg,'--assets-sha256','0'*64)
    cli('aux-val','--registration-sha256',reg,'--assets-sha256',areg);cli('lock','--registration-sha256',reg,'--assets-sha256',areg);locked=sha(work/'locks.json')
    bad=load_json_for_test=json.loads((work/'locks.json').read_text());del bad['assets_registration'];badpath=root/'bad-lock.json';badpath.write_text(json.dumps(bad));badpath.with_suffix('.sha256').write_text(sha(badpath))
    with patch('PIL.Image.open',side_effect=AssertionError('pixel opened')),self.assertRaises((KeyError,ValueError,PermissionError)):heldout_manifest.PixelGate('test',badpath,sha(badpath),images)
    bad=json.loads((work/'locks.json').read_text());bad['assets_registration']['sha256']='0'*64;badpath2=root/'wrong-lock.json';badpath2.write_text(json.dumps(bad));badpath2.with_suffix('.sha256').write_text(sha(badpath2))
    with patch('PIL.Image.open',side_effect=AssertionError('pixel opened')),self.assertRaises((KeyError,ValueError,PermissionError)):heldout_manifest.PixelGate('test',badpath2,sha(badpath2),images)
    cli('test-main','--registration-sha256',reg,'--lock-sha256',locked);cli('test-aux','--registration-sha256',reg,'--lock-sha256',locked);cli('analysis','--registration-sha256',reg,'--lock-sha256',locked)
    self.assertTrue((work/'analysis'/'analysis.json').is_file());self.assertTrue((work/'analysis'/'report.md').is_file())
    self.assertEqual(json.loads((work/'registration.json').read_text())['render_policy'],{'name':'Pillow.ImageFont.Layout.BASIC','entry_sha256':sha(HERE/'render_entry.py')})
    for label,target in (('t-20261111-train','train.py'),('t-20261111-val','score.py'),('t-20261111-replay','replay.py'),('erase-val','erase_guard.py'),('test-c-20261111','score_test.py')):
     command=json.loads((work/'stages'/(label+'.receipt.json')).read_text())['command'];self.assertEqual(Path(command[1]).name,'render_entry.py');self.assertEqual(command[2],target)
     if label=='erase-val':self.assertEqual(command[0],'synthetic-erase')
if __name__=='__main__':unittest.main()
