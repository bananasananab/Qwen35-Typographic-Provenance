"""Per-model statistics producer; imports only public schema, arrays and arithmetic."""
import json,pathlib
import numpy as np
import core

def unit(job):
    model_index,model_id,keys,natural_path,main_path,weights_path,labels_path,output=job
    out=pathlib.Path(output)
    natural=np.load(natural_path,mmap_mode='r',allow_pickle=False)[model_index]
    main=np.load(main_path,mmap_mode='r',allow_pickle=False)[model_index]
    labels=np.load(labels_path,allow_pickle=False)
    weights=np.load(weights_path,mmap_mode='r',allow_pickle=False)
    scores=core.scores_from_logits(natural,main)
    selected=[k for k in keys if k['model']==model_id and k['family']!='classification']
    samples=[];den=[]
    for key in selected:
        values,denominator=core.continuous_samples(scores,labels,key);samples.append(values);den.append(denominator)
    sample=np.asarray(samples,dtype='<f8');den=np.asarray(den,dtype='<i4')
    grouped=np.sum(sample,axis=2,dtype=np.float64).T
    # Each draw has 300/300 class multiplicities; denominators therefore stay fixed.
    draws=np.empty((len(selected),len(weights)+1),dtype='<f8')
    draws[:,0]=np.sum(grouped,axis=0,dtype=np.float64)/den
    for start in range(0,len(weights),1000):
        stop=min(start+1000,len(weights));draws[:,start+1:stop+1]=(np.asarray(weights[start:stop],dtype=np.float64)@grouped/den).T
    group_counts=core.count_vectors(scores,labels)
    packed=np.transpose(group_counts,(3,0,1,2,4)).reshape(len(labels),-1)
    counts=np.empty((len(weights)+1,packed.shape[1]),dtype='<i4');counts[0]=np.sum(packed,axis=0,dtype=np.int32)
    for start in range(0,len(weights),1000):
        stop=min(start+1000,len(weights));counts[start+1:stop+1]=np.asarray(weights[start:stop],dtype=np.int32)@packed
    counts=np.transpose(counts.reshape((len(weights)+1,2,11,3,5)),(1,2,3,0,4))
    if not np.isfinite(draws).all():raise ValueError('nonfinite continuous results')
    np.save(out/f'model-{model_index:02d}-predictions.npy',(scores>0).astype('u1'),allow_pickle=False)
    np.save(out/f'model-{model_index:02d}-samples.npy',sample,allow_pickle=False)
    np.save(out/f'model-{model_index:02d}-denominators.npy',den,allow_pickle=False)
    np.save(out/f'model-{model_index:02d}-draws.npy',draws,allow_pickle=False)
    np.save(out/f'model-{model_index:02d}-counts.npy',counts,allow_pickle=False)
    (out/f'model-{model_index:02d}-indices.json').write_text(json.dumps([k['key_index'] for k in selected]),encoding='utf8')
    return {'model_index':model_index,'model_id':model_id,'continuous_keys':len(selected),'counts_shape':list(counts.shape)}
