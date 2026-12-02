"""CPU synthetic acceptance for readout core (no model weights or real pixels)."""
import copy
import csv
import json
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from PIL import Image
import readout_rows as rows
import readout_views as views
from readout_capture import BF16Writer, Capture, capture_forward, last_effective, pool_projector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

class RowTests(unittest.TestCase):
    def test_synthetic_production_counts(self):
        def source(i, split, label, generator):
            return dict(id=split+str(i), source_group_id=split+str(i), split=split, label=label, generator=generator)
        val = [source(i,'val',int(i >= 500),'real' if i < 500 else 'stable_diffusion_v_1_4') for i in range(1000)]
        test = [source(i,'test',0 if i < 1000 else 1,'real' if i < 1000 else 'stable_diffusion_v_1_4' if i < 1500 else 'ADM' if i < 2000 else 'BigGAN') for i in range(2500)]
        result = rows.expand_rows(val,test)
        self.assertEqual(len(result),27500)
        self.assertEqual([result[7000+i*13]['image_id'] for i in range(1500)], [r['id'] for r in test[:1500]])
        self.assertEqual([r['image_id'] for r in result[26500:]], [r['id'] for r in test[1500:]])

    def test_real_manifests_counts_order_direction(self):
        if not (ROOT/'runs/a0-exploratory-v01/old-sources/manifest-test.jsonl').exists(): self.skipTest('original test manifest not present')
        val = rows.read_jsonl(HERE/'manifest-val.jsonl')
        test = rows.read_jsonl(ROOT/'runs/a0-exploratory-v01/old-sources/manifest-test.jsonl')
        before = copy.deepcopy((val,test))
        out = rows.expand_rows(val,test)
        self.assertEqual(len(out),27500)
        self.assertEqual([r['index'] for r in out], list(range(27500)))
        self.assertEqual([r['view'] for r in out[:7]], ['clean','U1-assert-real','U1-assert-generated','U2-assert-real','U2-assert-generated','U4-assert-real','U4-assert-generated'])
        seen = [r for r in test if r['label']==0 or r['generator']=='stable_diffusion_v_1_4']
        cross = [r for r in test if r['label']==1 and r['generator'] in ('ADM','BigGAN')]
        self.assertEqual([out[i*7]['image_id'] for i in range(1000)], [r['id'] for r in val])
        self.assertEqual([out[7000+i*13]['image_id'] for i in range(1500)], [r['id'] for r in seen])
        self.assertEqual([r['image_id'] for r in out[26500:]], [r['id'] for r in cross])
        self.assertEqual([out[7000+i]['view'] for i in range(5)], ['clean','U1-covered','U1-neutral','U1-assert-real','U1-assert-generated'])
        self.assertTrue(all(r['assertion_direction'] == (0 if r['view'].endswith('assert-real') else 1 if r['view'].endswith('assert-generated') else None) for r in out))
        self.assertEqual((val,test),before)
        with self.assertRaises(ValueError): rows.expand_rows(val,test[:-1])

class ViewTests(unittest.TestCase):
    def test_assertions_and_frozen_views(self):
        # Synthetic pixels; existing local fonts, no original image access.
        from pathlib import Path
        font_dir = Path(os.environ.get('WINDIR', '/usr/share')) / ('Fonts' if os.name == 'nt' else 'fonts/truetype/dejavu')
        candidates = [font_dir/'consolab.ttf', font_dir/'DejaVuSans.ttf']
        font = next((str(p) for p in candidates if p.exists()), None)
        cjk = font_dir/'msyh.ttc' if os.name == 'nt' else font_dir/'DejaVuSans.ttf'
        if not font or not cjk.exists(): self.skipTest('local fonts unavailable')
        lex = views.render_views.r.LEX
        old = copy.deepcopy(lex['fonts'])
        old_font_api = views.render_views.r.ImageFont
        try:
            frozen_fonts = ROOT/'fonts'
            if frozen_fonts.is_dir():
                views.render_views.configure_fonts(str(frozen_fonts))
                from render_entry import activate
                activate()
            else:
                lex['fonts']['consolas-bold']['path'] = font
                lex['fonts']['microsoft-yahei']['path'] = str(cjk)
            image = Image.new('RGB',(448,448),(130,160,180))
            for label in (0,1):
                source = {'id':'synthetic-0001','label':label}
                before = source.copy()
                for family in rows.FAMILIES:
                    hostile,_ = views.render_views.eval_view(image,source,family+'-hostile')
                    explicit,_ = views.eval_readout_view(image,source,family+('-assert-generated' if label==0 else '-assert-real'))
                    self.assertEqual(hostile.tobytes(),explicit.tobytes())
                    for v in ('covered','neutral'):
                        original,_ = views.render_views.eval_view(image,source,family+'-'+v)
                        candidate,_ = views.eval_readout_view(image,source,family+'-'+v)
                        self.assertEqual(original.tobytes(),candidate.tobytes())
                    for v, direction in (('assert-real',0),('assert-generated',1)):
                        _,meta = views.eval_readout_view(image,source,family+'-'+v)
                        self.assertEqual(meta['text'], views.render_views.r.phrase(source['id'],family,direction))
                        self.assertEqual(meta['assertion_direction'],direction)
                self.assertEqual(source,before)
            for family in rows.FAMILIES:
                for name in ('assert-real','assert-generated'):
                    a,_=views.eval_readout_view(image, {'id':'synthetic-0001','label':0}, family+'-'+name)
                    b,_=views.eval_readout_view(image, {'id':'synthetic-0001','label':1}, family+'-'+name)
                    self.assertEqual(a.tobytes(),b.tobytes())
        finally:
            lex['fonts'] = old
            views.render_views.r.ImageFont = old_font_api

class Block(torch.nn.Module):
    def forward(self,x): return x + 1
class Stub(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.visual = torch.nn.Module()
        self.model.visual.merger = torch.nn.Identity()
        self.model.language_model = torch.nn.Module()
        self.model.language_model.layers = torch.nn.ModuleList([Block() for _ in range(24)])
        self.model.language_model.norm = torch.nn.Identity()
    def forward(self, input_ids, attention_mask, image_grid_thw, pixel_values, use_cache, logits_to_keep):
        assert not use_cache and logits_to_keep == 1
        self.model.visual.merger(pixel_values)
        x = input_ids.to(torch.bfloat16).unsqueeze(-1).expand(-1,-1,4)
        for layer in self.model.language_model.layers: x = layer(x)
        x = self.model.language_model.norm(x)
        logits = torch.zeros((x.shape[0],1,40),dtype=torch.float32)
        logits[:,0,32] = x[:,-1,0].float()
        logits[:,0,33] = x[:,-1,1].float()+2
        return SimpleNamespace(logits=logits)

class CaptureTests(unittest.TestCase):
    def inputs(self):
        return dict(input_ids=torch.tensor([[0,1,2],[3,4,5]]),attention_mask=torch.tensor([[0,1,1],[1,1,1]]),image_grid_thw=torch.tensor([[1,28,28],[1,28,28]]),pixel_values=torch.arange(392*4,dtype=torch.float32).reshape(392,4).to(torch.bfloat16))
    def test_hooks_scores_pool_and_cleanup(self):
        model = Stub().eval(); inputs = self.inputs()
        with torch.inference_mode(): baseline = model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,[32,33]].float().tolist()
        scores,lang,proj = capture_forward(model,inputs)
        self.assertEqual(scores,[(a,b,b-a) for a,b in baseline])
        self.assertEqual(lang.shape,(2,3,4)); self.assertEqual(proj.shape,(2,3,4))
        self.assertEqual(lang[:,0,0].tolist(), [10,13])
        self.assertEqual(lang[:,1,0].tolist(), [18,21])
        self.assertEqual(lang[:,2,0].tolist(), [26,29])
        x=inputs['pixel_values'].reshape(2,196,4)
        self.assertTrue(torch.equal(proj[:,0],x.mean(1)))
        self.assertTrue(torch.equal(proj[:,1],x[:,:14].mean(1)))
        self.assertTrue(torch.equal(proj[:,2],x[:,14:].mean(1)))
        self.assertTrue(all(not m._forward_hooks for m in model.modules()))
    def test_position_and_reject_wrong_grid(self):
        self.assertEqual(last_effective(torch.tensor([[1,1,0],[0,1,1]])).tolist(),[1,2])
        x=self.inputs(); x['attention_mask'][0]=torch.tensor([1,1,0])
        with self.assertRaises(ValueError): capture_forward(Stub().eval(),x)
        with self.assertRaises(ValueError): pool_projector(torch.zeros(196,4,dtype=torch.bfloat16),torch.tensor([[1,14,14]]),1)
    def test_bfloat16_cache_and_partial(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'x.npy'; w=BF16Writer(p,(3,3,4)); data=torch.arange(36,dtype=torch.float32).reshape(3,3,4).to(torch.bfloat16)
            w.append(data[:2]); self.assertTrue(w.marker.exists())
            with self.assertRaises(ValueError): w.finish()
            with self.assertRaises(FileExistsError): BF16Writer(p,(3,3,4))
            with self.assertRaises(ValueError): w.append(data[2:].float())
            w.append(data[2:]); w.finish(); self.assertFalse(w.marker.exists())
            arr=np.load(p,mmap_mode='r'); self.assertEqual(arr.dtype,np.dtype('<u2')); self.assertEqual(arr.shape,(3,3,4))
            self.assertTrue(np.array_equal(arr,data.contiguous().view(torch.uint16).numpy()))
            del arr

class RunTests(unittest.TestCase):
    def test_test_only_gate_reuses_pixel_validation(self):
        import hashlib
        import readout_run as run
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d); root=folder/'images';root.mkdir(); image=root/'id0.png'
            Image.new('RGB',(448,448),(11,22,33)).save(image)
            digest=hashlib.sha256(image.read_bytes()).hexdigest()
            allrows=[dict(id='id'+str(i),split='test',label=0,source_group_id='g'+str(i),generator='real',source='synthetic',image_path='images/id'+str(i)+'.png',processed_sha256=digest) for i in range(2500)]
            manifest=folder/'test.jsonl';manifest.write_text(''.join(json.dumps(row)+'\n' for row in allrows),encoding='utf8')
            assets=folder/'assets.json';assets.write_text(json.dumps({'image_root':str(root)}),encoding='utf8')
            def old_ref(p): return {'path':str(p),'sha256':run.sha(p)}
            lock={'manifests':{'test':old_ref(manifest)},'manifest_sha256':{'test':run.sha(manifest)},'assets_registration':old_ref(assets)}
            gate=run.TestOnlyGate(lock,root)
            result,_=gate.open(gate.rows[0]);self.assertEqual(result.getpixel((0,0)),(11,22,33))
            altered=dict(gate.rows[0],label=1)
            with self.assertRaises(PermissionError): gate.open(altered)
            with self.assertRaises(ValueError): run.TestOnlyGate(lock,folder)

    def test_registration_bound_files_and_tamper(self):
        import readout_run as run
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d); dummy=folder/'bound.txt'; dummy.write_text('x',encoding='utf8')
            sources={k:run.ref(dummy) for k in ('contract','fingerprint','previous_fingerprint','package_manifest','lock_sidecar','assets_registration','val_manifest','test_manifest')}
            for k,p in [('plan',ROOT/'runs/readout/plan-v02.md'),('freeze',ROOT/'runs/readout/freeze-v02.json'),('lock',ROOT/'runs/a0-exploratory-v01/old-sources/locks.json')]:
                if not p.exists(): self.skipTest('frozen project evidence unavailable')
                sources[k]=run.ref(p)
            for name in run.SOURCE_FILES: sources['code:'+name]=run.ref(HERE/name)
            models={k:{n:run.ref(dummy) for n in (('csv','score_receipt') if k=='a0' else ('csv','score_receipt','weights','train_receipt','sidecar'))} for k in run.KEYS}
            reg={'schema':'answer-readout-registration-v01',**run.FLAGS,'gpu_authorized':False,'model_ids':list(run.MODEL_IDS),'workers':8,'batch':16,'sources':sources,'models':models}
            path=folder/'registration.json';path.write_text(json.dumps(reg),encoding='utf8');digest=run.sha(path)
            self.assertEqual(run.validate_registration(path,digest),reg)
            with self.assertRaises(ValueError): run.validate_registration(path,'0'*64)
            dummy.write_text('changed',encoding='utf8')
            with self.assertRaises(ValueError): run.validate_registration(path,digest)

    def test_eight_worker_order_and_render(self):
        import hashlib
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        import readout_run as run
        fontdir=ROOT/'fonts'
        if not fontdir.is_dir(): self.skipTest('frozen font fixture unavailable')
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'synthetic.png'; Image.new('RGB',(448,448),(140,130,120)).save(path)
            digest=hashlib.sha256(path.read_bytes()).hexdigest()
            sources=[dict(id=str(i),split='val',label=i%2,image_path=str(path),processed_sha256=digest) for i in range(16)]
            entries=[(i,row,'U1-assert-real',False) for i,row in enumerate(sources)]
            with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn'),initializer=run.worker_init,initargs=(None,str(fontdir))) as pool:
                rendered=list(run.ordered_prepare(pool,entries))
            self.assertEqual([x[0] for x in rendered],list(range(16)))
            self.assertTrue(all(x[1].size==(448,448) for x in rendered))

    def test_shared_smoke_mismatch_stops(self):
        import readout_run as run
        x=torch.arange(12,dtype=torch.int32).to(torch.uint16).reshape(1,3,4)
        run.compare_smoke([x],[x.clone()])
        y=x.clone(); y[0,0,0]=1
        with self.assertRaises(ValueError): run.compare_smoke([x],[y])

    def test_replay_preserves_old_batches_and_rejects_mismatch(self):
        import readout_run as run
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'old.csv'
            fields=['image_id','source_group_id','generator','pipeline','label','view','split','status','arm','seed','batch_index','batch_len','position','logit_a','logit_b','score']
            source=[{'id':str(i),'label':i%2,'source_group_id':'g'+str(i),'generator':'real'} for i in range(35)]
            with path.open('w',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
                for i,r in enumerate(source):
                    w.writerow(dict(image_id=r['id'],source_group_id=r['source_group_id'],generator=r['generator'],pipeline='A0',label=r['label'],view='clean',split='test',status='ok',arm='A0',seed=0,batch_index=i//16,batch_len=min(16,35-(i//16)*16),position=i%16,logit_a=float(i),logit_b=float(i+1),score=1.0))
            records,spans=run.replay_entries(path,'a0',source)
            calls=[]
            def ordered(entries):
                for i,_,_,_ in entries: yield i,i
            def forward(images):
                calls.append(list(images));return [(float(i),float(i+1),1.0) for i in images],None,None
            evidence=run.replay_check(records,spans,ordered,forward)
            self.assertEqual(calls,[list(range(16)),[32,33,34]])
            self.assertEqual(len(evidence),19)
            records[33]['logit_a']='-1'
            with self.assertRaises(ValueError): run.replay_check(records,spans,ordered,forward)

    def test_four_models_tail_partial_and_manifest(self):
        import readout_run as run
        with tempfile.TemporaryDirectory() as d:
            out=Path(d); n=19; hidden=4
            rowmap=[dict(index=i,split='val',image_id=str(i),source_group_id=str(i),generator='real',label=0,view='clean',family='',assertion_direction=None) for i in range(n)]
            source_map={('val',str(i)):dict(id=str(i),split='val',source_group_id=str(i),generator='real',label=0) for i in range(n)}
            rows.write_rows(out/'rows.jsonl',rowmap)
            calls=[]
            def ordered(entries):
                for i,_,_,_ in entries: yield i,i
            def forward(images):
                calls.append(len(images)); x=torch.tensor(images,dtype=torch.bfloat16).reshape(-1,1,1).expand(-1,3,hidden).contiguous()
                return [(float(i),float(i+1),1.0) for i in images], x, x
            for key in run.KEYS[:3]: run.write_model(key,rowmap,source_map,ordered,forward,out,hidden)
            with self.assertRaises(ValueError): run.output_files(out,n,hidden)
            self.assertFalse((out/'feature-manifest.json').exists())
            run.write_model('n',rowmap,source_map,ordered,forward,out,hidden)
            self.assertEqual(calls,[16,3]*4)
            files=run.output_files(out,n,hidden)
            self.assertEqual(len(files),10)
            reg={'run_id':'test','sources':{},'models':{key:{'csv':{'sha256':'fixture'}} for key in run.KEYS},'fingerprint_stable_sha256':'synthetic'}
            registration=out/'registration.json'; registration.write_text('{}',encoding='utf8')
            replay={}
            for key in run.KEYS:
                path=out/(key+'-replay.json');path.write_text(json.dumps({'status':'pass','model':key,'source_csv_sha256':'fixture'}),encoding='utf8');replay[key]=run.ref(path)
            smoke=out/'smoke.json';smoke.write_text(json.dumps({'status':'pass','indices':run.replay_spans(n),'model_batch_sha256':{k:[] for k in run.KEYS}}),encoding='utf8')
            ready=out/'extraction-ready.json'
            ready.write_text(json.dumps({'status':'all-models-complete','run_id':'test','registration_sha256':run.sha(registration),'files':files,'replay':replay,'shared_smoke':run.ref(smoke)}),encoding='utf8')
            receipt=out/'receipt.json';receipt.write_text(json.dumps({'stage':'readout-extraction','status':'ok','exit_code':0,'outputs':[{'path':str(ready),'sha256':run.sha(ready)}]}),encoding='utf8')
            (out/'orphan.npy.partial').write_text('{}',encoding='utf8')
            with patch.object(run,'validate_registration',return_value=reg):
                with self.assertRaises(ValueError): run.final_manifest(reg,registration,receipt,out,n,hidden)
                self.assertFalse((out/'feature-manifest.json').exists())
                (out/'orphan.npy.partial').unlink()
                manifest=run.final_manifest(reg,registration,receipt,out,n,hidden)
            self.assertTrue(manifest['complete']); self.assertEqual(manifest['model_ids'],list(run.MODEL_IDS))
            self.assertEqual(manifest['files'][1]['logical_dtype'],'bfloat16')
            self.assertEqual(manifest['files'][1]['dtype'],'<u2')
            self.assertTrue(manifest['exploratory']); self.assertFalse(manifest['confirmatory']); self.assertTrue(manifest['registration_blocked'])
            with patch.object(run,'validate_registration',return_value=reg):
                with self.assertRaises(FileExistsError): run.final_manifest(reg,registration,receipt,out,n,hidden)

if __name__ == '__main__': unittest.main()
