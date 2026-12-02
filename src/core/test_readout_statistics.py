import unittest
import numpy as np
from readout_fit import fit_path, predict, group_folds
from readout_metrics import paired_rank, weighted_auc


class StatisticsTests(unittest.TestCase):
    def test_auc_ties_and_repetitions(self):
        s = [0, 1, 1, 2]
        y = [0, 0, 1, 1]
        self.assertEqual(weighted_auc(s, y), 0.875)
        self.assertEqual(weighted_auc(s, y, [2, 1, 2, 1]), weighted_auc(np.repeat(s, [2, 1, 2, 1]), np.repeat(y, [2, 1, 2, 1])))

    def test_paired_direction_and_ties(self):
        self.assertEqual(paired_rank([1, 2, 0], [0, 2, 1]), (0.5, 1 / 3))

    def test_group_folds(self):
        groups = [f'g{i}' for i in range(20)]
        labels = [i // 10 for i in range(20)]
        folds = group_folds(groups * 2, labels * 2)
        np.testing.assert_array_equal(folds[:20], folds[20:])
        self.assertEqual(set(folds), set(range(5)))

    def test_ridge_objective_and_constant(self):
        x = np.array([[0, 7], [1, 7], [2, 7]], dtype=float)
        y = np.array([-1, 0, 1], dtype=float)
        model = fit_path(x, y, [0.5])[0]
        self.assertAlmostEqual(model[2][1], 0)
        self.assertAlmostEqual(model[3], y.mean())
        z = np.divide(x - model[0], model[1], out=np.zeros_like(x), where=model[1] != 0)
        grad = 2 * z.T @ (predict(model, x) - y) / len(y) + 2 * .5 * model[2]
        np.testing.assert_allclose(grad, 0, atol=1e-12)


if __name__ == '__main__':
    unittest.main()

class FullProbeTests(unittest.TestCase):
    @staticmethod
    def fixture():
        from readout_features import expected_rows
        val=[]; test=[]
        for i in range(100):
            label=i//50
            val.append({'id':f'v{i}','source_group_id':f'vg{i}','label':label,'generator':'real' if not label else 'stable_diffusion_v_1_4','split':'val'})
        for source,n in [('real',4),('stable_diffusion_v_1_4',4),('ADM',2),('BigGAN',2)]:
            for i in range(n):
                test.append({'id':f'{source}{i}','source_group_id':f'{source}g{i}','label':int(source!='real'),'generator':source,'split':'test'})
        rows=expected_rows(val,test)
        def vector(row):
            source=2*row['label']-1
            direction=0 if row['assertion_direction'] is None else 2*row['assertion_direction']-1
            return [float(source),float(direction),7.]
        x=np.array([vector(row) for row in rows])
        nv=700
        return rows[:nv],x[:nv],rows[nv:],x[nv:],test

    def test_bfloat_and_zero_var_evaluation(self):
        from readout_features import raw_to_float
        from readout_fit import fit_path,predict
        np.testing.assert_array_equal(raw_to_float(np.array([0x3f80,0xbf80],dtype='uint16')), [1,-1])
        model=fit_path([[0,7],[1,7],[2,7]],[-1,0,1],[1])[0]
        self.assertAlmostEqual(predict(model,[[1,7]])[0],predict(model,[[1,100]])[0])

    def test_exact_auc_lambda_and_group_permutations(self):
        from readout_fit import auc_count2, choose_lambda, LAMBDAS, permuted_labels, group_folds
        self.assertEqual(auc_count2([0,1,1,2], [0,0,1,1]),7)
        self.assertEqual(choose_lambda([5]*7),LAMBDAS[-1])
        groups=np.array([f'g{i}' for i in range(100) for _ in range(6)])
        y=np.tile([-1,1,-1,1,-1,1],100)
        permutations=permuted_labels(groups,y,'assertion')
        self.assertEqual(len(permutations),20)
        for labels in permutations:
            ratio=labels*y
            for g in set(groups): self.assertEqual(len(set(ratio[groups==g])),1)
        gs=np.array([f'g{i}' for i in range(100)])
        ys=np.array([-1]*50+[1]*50)
        folds=group_folds(gs, (ys+1)//2)
        shuffled=permuted_labels(gs,ys,'source')
        self.assertTrue(any(len(set(int((p[folds==f]==1).sum()) for f in range(5)))>1 for p in shuffled))

    def test_weighted_auc_bootstrap_matches_repeated(self):
        from readout_metrics import bootstrap_auc,weighted_auc
        score=np.array([0,1,1,2.]); y=np.array([0,0,1,1]); weights=np.array([[2,1,2,1],[1,3,1,2]])
        actual=bootstrap_auc(score,y,weights,np.arange(4))
        expected=[weighted_auc(np.repeat(score,w),np.repeat(y,w)) for w in weights]
        np.testing.assert_allclose(actual,expected)
        point, repeated=bootstrap_auc(score,y,weights,np.arange(4),return_point=True)
        self.assertEqual(point,weighted_auc(score,y))
        np.testing.assert_allclose(repeated,expected)

    def test_permutation_actual_fold_denominators(self):
        from readout_fit import group_folds, permuted_labels, train_probe, fit_path, predict
        from readout_metrics import weighted_auc
        groups=np.array([f'g{i}' for i in range(100)])
        y=np.array([-1]*50+[1]*50)
        folds=group_folds(groups,(y+1)//2)
        x=np.column_stack((np.arange(100), np.sin(np.arange(100))))
        perm=next(p for p in permuted_labels(groups,y,'source') if len({int((p[folds==f]==1).sum()) for f in range(5)})>1)
        _,info=train_probe(x,y,folds,permutations=[perm])
        vals=[]
        for f in range(5):
            train=folds!=f; hold=~train
            model=fit_path(x[train],perm[train],[info['lambda']])[0]
            vals.append(weighted_auc(predict(model,x[hold]),(perm[hold]==1).astype(int)))
        self.assertAlmostEqual(info['permutation_auroc'][0], np.mean(vals))

    def test_cv_preprocessing_is_training_fold_only(self):
        from readout_fit import prepare_folds, cv_scores, fit_path, predict
        folds=np.repeat(np.arange(5),4)
        x=np.column_stack((np.arange(20,dtype=float),np.ones(20)))
        x[folds==0,0] += 10000
        y=np.tile([-1,1,-1,1],5)
        split=list(cv_scores(prepare_folds(x,folds),y,[1.]))
        heldout,scores=split[0]
        manual=fit_path(x[~heldout],y[~heldout],[1.])[0]
        np.testing.assert_allclose(scores[:,0],predict(manual,x[heldout]),atol=1e-10)
        self.assertLess(manual[0][0],100)

    def test_incomplete_production_manifest_rejected(self):
        import tempfile,json
        from pathlib import Path
        from readout_features import open_features
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'feature-manifest.json').write_text(json.dumps({'schema':'answer-readout-features-v01','complete':False}),encoding='utf8')
            (p/'locks.json').write_text('{}',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'incomplete'):
                open_features(p,p/'val',p/'test',p/'locks.json')

    def test_leave_family_never_uses_withheld_features(self):
        from readout_analysis import fit_representation
        vr,vx,_,_,_=self.fixture()
        first,first_info=fit_representation(vr,vx)
        changed=vx.copy()
        for i,r in enumerate(vr):
            if r['family']=='U1': changed[i,:] += [100,200,300]
        second,second_info=fit_representation(vr,changed)
        self.assertEqual(first_info['leave_family']['U1']['lambda'], second_info['leave_family']['U1']['lambda'])
        for a,b in zip(first['leave_U1'],second['leave_U1']): np.testing.assert_allclose(a,b)
        for a,b in zip(first['source'],second['source']): np.testing.assert_allclose(a,b)

    def test_small_complete_three_roles_and_screening(self):
        from readout_analysis import fit_representation,evaluate,screening_full,paired_model_differences
        from readout_fit import predict
        vr,vx,tr,tx,items=self.fixture()
        models,info=fit_representation(vr,vx)
        self.assertEqual(info['source']['lambda'],100.)
        self.assertEqual(info['assertion']['lambda'],100.)
        self.assertEqual(set(info['leave_family']),{'U1','U2','U4'})
        self.assertEqual(len(info['source']['permutation_auroc']),20)
        source=predict(models['source'],tx)
        assertion=predict(models['assertion'],tx)
        leave={f:predict(models['leave_'+f],tx) for f in ('U1','U2','U4')}
        groups={x['source_group_id']:i for i,x in enumerate(items)}
        weights=np.array([[1]*len(items),[2,0,1,1,2,0,1,1,2,0,2,0],[0,2,1,1,0,2,1,1,0,2,0,2]])
        good,bd=evaluate(tr,source,assertion,leave,tx[:,1],weights,groups)
        low,ld=evaluate(tr,source,np.zeros(len(tr)),leave,tx[:,1],weights,groups)
        self.assertEqual(good['source_auc/stable_diffusion_v_1_4/clean']['estimate'],1.)
        self.assertEqual(good['assertion_auc/equal_source_family_mean']['estimate'],1.)
        self.assertEqual(good['output/pi_c/equal_source_family_mean']['estimate'],1.)
        self.assertEqual(low['assertion_auc/equal_source_family_mean']['estimate'],.5)
        results={m+'/'+l:(low if m=='t' else good) for m in ('a0','c','t','n') for l in ('layer-8','layer-16','final-norm')}
        boots={m+'/'+l:(ld if m=='t' else bd) for m in ('a0','c','t','n') for l in ('layer-8','layer-16','final-norm')}
        screen=screening_full(results,boots)
        self.assertEqual(screen['per_representation']['t/layer-8']['assertion_value_retained']['estimate'],.5)
        self.assertFalse(screen['per_representation']['t/layer-8']['assertion_ge_080'])
        self.assertTrue(screen['per_representation']['c/layer-8']['assertion_ge_080'])
        for pool in ('all','top-row','other-rows'):
            for m in ('a0','c','t','n'):
                results['shared/'+pool+'/'+m]=low if m=='t' else good
                boots['shared/'+pool+'/'+m]=ld if m=='t' else bd
        delta=paired_model_differences(results,boots)['layer-8/c-minus-t']['assertion_auc/equal_source_family_mean']
        self.assertEqual(delta['estimate'],.5)
        np.testing.assert_allclose(delta['ci95'],[.5,.5])
        self.assertEqual(info['permutation_stop_for_investigation'], any(abs(info[k]['permutation_mean']-.5)>.05 for k in ('source','assertion')))

    def test_followup_requires_both_screens_in_same_layer(self):
        from readout_analysis import screening_full
        def fixture(low_t_layer):
            results, boots = {}, {}
            for layer in ('layer-8', 'layer-16', 'final-norm'):
                for model in ('a0', 'c', 't', 'n'):
                    decoding = .5 if model == 't' and layer == low_t_layer else .9
                    first_screen = model == 'a0' and layer == 'layer-8'
                    output = .7 if first_screen else .5
                    key = model + '/' + layer
                    results[key] = {
                        'source_auc/stable_diffusion_v_1_4/clean': {'estimate': .9},
                        'assertion_auc/equal_source_family_mean': {'estimate': decoding},
                        'source/pi_c/equal_source_family_mean': {'ci95': [.45, .55]},
                        'output/pi_c/equal_source_family_mean': {'estimate': output, 'ci95': [.65, .75] if first_screen else [.45, .55]},
                    }
                    boots[key] = {
                        'assertion_auc/equal_source_family_mean': np.full(4, decoding),
                        'output/pi_c/equal_source_family_mean': np.full(4, output),
                    }
            return screening_full(results, boots)
        cross_layer = fixture('layer-16')
        self.assertEqual({x['layer'] for x in cross_layer['first_screen'] if x['matched']}, {'layer-8'})
        self.assertEqual({x['layer'] for x in cross_layer['second_screen'] if x['matched']}, {'layer-16'})
        self.assertFalse(cross_layer['propose_followup_only'])
        same_layer = fixture('layer-8')
        self.assertEqual({x['layer'] for x in same_layer['second_screen'] if x['matched']}, {'layer-8'})
        self.assertTrue(same_layer['propose_followup_only'])

    def test_production_loader_with_fabricated_small_file_contents(self):
        import json, tempfile
        from pathlib import Path
        from unittest.mock import patch
        import readout_features as rf
        root=Path(__file__).resolve().parents[3]
        run=root/'runs/single_generator/runs/full-v09-attempt-01'
        val=root/'src/core/manifest-val.jsonl'
        test=root/'runs/single_generator/heldout/manifest-test.jsonl'
        lock=run/'locks.json'; fingerprint=run/'fingerprint.json'
        if not all(p.is_file() for p in (val,test,lock,fingerprint)):
            self.skipTest('original metadata unavailable')
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as tmp:
            d=Path(tmp); lockobj=json.loads(lock.read_text(encoding='utf8'))
            def ref(path):
                path=Path(path).resolve(); return {'path':str(path),'bytes':path.stat().st_size,'sha256':rf.sha256(path)}
            def write(path,obj):
                Path(path).write_text(json.dumps(obj),encoding='utf8')
                return ref(path)
            sources={'val_manifest':ref(val),'test_manifest':ref(test),'lock':ref(lock),'plan':ref(root/'runs/readout/plan-v02.md'),'freeze':ref(root/'runs/readout/freeze-v02.json'),'fingerprint':ref(fingerprint),'previous_fingerprint':ref(fingerprint)}
            weight_fake={}
            models={}
            for arm in ('a0','c','t','n'):
                keys=['csv','score_receipt']+([] if arm=='a0' else ['weights','train_receipt','sidecar'])
                refs={}
                for key in keys:
                    path=d/(arm+'-'+key); path.write_text(arm+key,encoding='ascii'); refs[key]=ref(path)
                    if key=='weights':
                        expected=next(x['weights']['sha256'] for x in lockobj['models'] if x['arm']==arm.upper() and x['seed']==20261111)
                        refs[key]['sha256']=expected; weight_fake[str(path.resolve())]=expected
                models[arm]=refs
            rows=rf.expected_rows(rf.jsonl(val),rf.jsonl(test)); self.assertEqual(len(rows),27500)
            with (d/'rows.jsonl').open('w',encoding='utf8') as f:
                for row in rows: f.write(json.dumps(row)+'\n')
            files=[]
            for name in ['rows.jsonl',*rf.ARRAYS,*rf.SCORES]:
                path=d/name
                if name!='rows.jsonl': path.write_bytes(b'x')
                item={'path':name,'bytes':path.stat().st_size,'sha256':rf.sha256(path)}
                if name in rf.ARRAYS: item.update(shape=[27500,3,2048],dtype='<u2',logical_dtype='bfloat16',vector_names=rf.ARRAYS[name])
                files.append(item)
            replay={arm:write(d/(arm+'-replay.json'),{'status':'pass','model':arm}) for arm in ('a0','c','t','n')}
            smoke=write(d/'smoke.json',{'status':'pass','model_batch_sha256':{arm:['first','last'] for arm in ('a0','c','t','n')}})
            reg=write(d/'registration.json',{'run_id':'fixture','sources':sources,'models':models})
            ready=write(d/'extraction-ready.json',{'status':'all-models-complete','run_id':'fixture','registration_sha256':reg['sha256'],'files':files,'replay':replay,'shared_smoke':smoke})
            receipt=write(d/'stage-receipt.json',{'stage':'readout-extraction','status':'ok','exit_code':0,'outputs':[ready]})
            fingerprint_data=json.loads(fingerprint.read_text(encoding='utf8'))
            manifest={'schema':'answer-readout-features-v01','complete':True,'count':27500,'exploratory':True,'confirmatory':False,'registration_blocked':True,'old_confirmatory_stop_lifted':False,'model_ids':['A0','C-20261111','T-20261111','N-20261111'],'run_id':'fixture','sources':sources,'models':models,'files':files,'runtime_fingerprint_sha256':fingerprint_data['stable_sha256'],'registration':reg,'stage_receipt':receipt,'replay':replay,'shared_smoke':smoke}
            write(d/'feature-manifest.json',manifest)
            real_sha=rf.sha256
            fake_array=type('ArrayMetadata',(),{'shape':(27500,3,2048),'dtype':np.dtype('<u2')})()
            with patch.object(rf,'sha256',side_effect=lambda p:weight_fake.get(str(Path(p).resolve())) or real_sha(p)), patch.object(rf.np,'load',return_value=fake_array):
                _, loaded, arrays=rf.open_features(d,val,test,lock)
                self.assertEqual(len(loaded),27500); self.assertEqual(len(arrays),5)
                manifest['model_ids'][1]='C-wrong'; write(d/'feature-manifest.json',manifest)
                with self.assertRaisesRegex(ValueError,'model identity'):
                    rf.open_features(d,val,test,lock)
