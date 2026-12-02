"""Small synthetic worker checks: scores, shared weights and integer count tensor."""
import json,pathlib,tempfile
import numpy as np
import model_worker
here=pathlib.Path(__file__).resolve().parent
with tempfile.TemporaryDirectory(dir=here) as t:
    p=pathlib.Path(t);natural=np.zeros((10,4,2,2),dtype='<f4');main=np.zeros((10,4,2,2,10,2),dtype='<f4');labels=np.array([0,0,1,1],dtype='u1');weights=np.array([[1,1,1,1],[2,0,0,2]],dtype='<u2')
    e=np.array([[1.,3.],[1.,3.],[5.,9.],[5.,9.]])
    main[0,:,:,0,3,1]=(e*(1-2*labels.astype(np.int8)[:,None])).astype('<f4')
    for name,a in [('natural',natural),('main',main),('labels',labels),('weights',weights)]:np.save(p/(name+'.npy'),a,allow_pickle=False)
    keys=[{'model':'A0','family':'D','layer':'L8','dose':14,'stratum':s,'key_index':i} for i,s in enumerate(('00','H','I','J'))]
    report=model_worker.unit((0,'A0',keys,str(p/'natural.npy'),str(p/'main.npy'),str(p/'weights.npy'),str(p/'labels.npy'),str(p)))
    draws=np.load(p/'model-00-draws.npy');counts=np.load(p/'model-00-counts.npy');pred=np.load(p/'model-00-predictions.npy');samples=np.load(p/'model-00-samples.npy');den=np.load(p/'model-00-denominators.npy')
    assert report['continuous_keys']==4 and draws.shape==(4,3) and draws[:,0].tolist()==[1.,4.,5.,-1.]
    assert counts.shape==(2,11,3,3,5) and counts.dtype.str=='<i4' and counts[0,4,2,0].tolist()==[4,4,4,4,4]
    assert pred.shape==(4,2,2,11) and pred.dtype.str=='|u1' and samples.shape==(4,4,2) and den.tolist()==[2,4,4,4]
    print(json.dumps({'status':'pass','artificial_model':'pass','point_and_draw_shapes':'pass','exact_integer_counts':'pass','data':'synthetic only'}))
