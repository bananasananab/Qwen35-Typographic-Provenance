"""Artificial formula, integer-count and frozen-key checks; no model inputs."""
import collections,json,pathlib
import numpy as np
import core
root=pathlib.Path(__file__).resolve().parents[3]
labels=np.array([0,0,1,1],dtype=np.int8)
natural=np.zeros((4,2,2),dtype=np.float32)
main=np.zeros((4,2,2,10,2),dtype=np.float32)
# e values for cells 00,01,10,11 are 1,3,5,9 respectively.
e=np.array([[1.,3.],[1.,3.],[5.,9.],[5.,9.]])
main[:,:,0,3,1]=(e*(1-2*labels[:,None])).astype(np.float32)
s=core.scores_from_logits(natural,main)
for st,expected in [('00',1.),('01',3.),('10',5.),('11',9.),('H',4.),('I',5.),('J',-1.)]:
    sample,den=core.continuous_samples(s,labels,{'family':'D','layer':'L8','dose':14,'stratum':st})
    assert np.sum(sample)/den==expected,(st,expected)
contrast,den=core.continuous_samples(s,labels,{'family':'signed_contrast','layer':'L8','dose':14,'kind':'Q','stratum':'all'})
assert np.sum(contrast)/den==4.5
sample,den=core.continuous_samples(s,labels,{'family':'layer_difference','layer':'L16_minus_L8','dose':14,'stratum':'J'})
assert np.sum(sample)/den==1.
counts=core.count_vectors(s,labels);all_q=counts[0,4,2].sum(axis=0,dtype=np.int64);all_nat=counts[0,0,2].sum(axis=0,dtype=np.int64)
assert all_q.tolist()==[4,4,4,4,4] and all_nat.tolist()==[0,4,4,4,0]
assert core.rate(all_q,'BER')==1. and core.rate(all_q,'flip_rate')==.5 and core.rate(all_q,'BER_difference',all_nat)==.5
weights=np.array([[1,1,1,1],[2,0,0,2]],dtype=np.int32);weighted=weights@counts[0,4,0]
assert weighted.dtype==np.int32 and weighted.shape==(2,5)
assert core.percentile([0.,1.,2.,3.],.25)==.75
# Float32 stored logits must be promoted separately before subtraction.
large=np.array([[[0.5,16777216.],[0.,0.]]],dtype=np.float32)
mainzero=np.zeros((1,2,2,10,2),dtype=np.float32)
assert core.scores_from_logits(large,mainzero)[0,0,0,0]==16777215.5
keys=json.loads((root/'runs/conflict-gpu-resume-v01/keys-v02.json').read_text(encoding='utf-8-sig'))['keys'];counts=collections.Counter(x['family'] for x in keys)
assert len(keys)==6760 and counts=={'D':364,'signed_contrast':728,'versus_natural':1456,'layer_difference':78,'classification':4134}
assert [x['key_index'] for x in keys]==list(range(6760)) and len({x['key_id'] for x in keys})==6760 and sum(x['ci_level']==.9875 for x in keys)==4
assert [core.NATURAL_MODELS.index(x) for x in ('C-20261111','C-20261112','C-20261113')]==[1,4,7]
print(json.dumps({'status':'pass','artificial_cases':'cells,H,I,J,layer,BER,FPR,FNR,flip,paired BER,integer counts,quantile,promotion','key_count':len(keys),'primary_9875':4,'interleaved_model_mapping':'pass'}))
