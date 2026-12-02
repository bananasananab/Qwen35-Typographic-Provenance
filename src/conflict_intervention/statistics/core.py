"""Typed statistics arithmetic for locked same-cloud logits; no runtime entry."""
import numpy as np

NATURAL_MODELS=('A0','C-20261111','T-20261111','N-20261111','C-20261112','T-20261112','N-20261112','C-20261113','T-20261113','N-20261113')
CONDITIONS=(('natural',None,None),('self',None,None),('F',None,None),('Q',14,-1),('Q',14,1),('random',14,-1),('random',14,1),('Q',16,-1),('Q',16,1),('random',16,-1),('random',16,1))
LAYERS=('L8','L16')
STRATA=('H','I','all')

def scores_from_logits(natural,main):
    natural=np.asarray(natural,dtype=np.float64);main=np.asarray(main,dtype=np.float64)
    if not np.isfinite(natural).all() or not np.isfinite(main).all():raise ValueError('nonfinite logits')
    s0=np.subtract(natural[...,1],natural[...,0]);s=np.subtract(main[...,1],main[...,0])
    # one model: natural [group,recipient,2]; main [group,recipient,layer,10,2]
    out=np.empty(main.shape[:-2]+(11,),dtype=np.float64)
    out[...,0]=s0[:,:,None];out[...,1:]=s
    return out

def condition(kind,dose,sign):
    return CONDITIONS.index((kind,dose,{'minus':-1,'plus':1}.get(sign,sign)))

def mask_and_denominator(labels,stratum):
    labels=np.asarray(labels,dtype=np.int8);a=np.arange(2)[None,:];y=labels[:,None]
    if stratum in ('00','01','10','11'):
        mask=(y==int(stratum[0])) & (a==int(stratum[1]));denominator=int(np.count_nonzero(labels==int(stratum[0])))
    elif stratum=='H':mask=(a!=y);denominator=len(labels)
    elif stratum=='I':mask=(a==y);denominator=len(labels)
    elif stratum=='all':mask=np.ones((len(labels),2),dtype=bool);denominator=2*len(labels)
    elif stratum=='J':
        mask=(a!=y).astype(np.int8)-(a==y).astype(np.int8);denominator=len(labels)
    else:raise ValueError('stratum')
    if denominator==0:raise ValueError('empty stratum')
    return mask,denominator

def d_samples(scores,labels,layer,dose):
    qminus=scores[:,:,layer,condition('Q',dose,-1)];qplus=scores[:,:,layer,condition('Q',dose,1)]
    rminus=scores[:,:,layer,condition('random',dose,-1)];rplus=scores[:,:,layer,condition('random',dose,1)]
    return np.multiply((1-2*np.asarray(labels,dtype=np.int8))[:,None],np.subtract(np.subtract(qplus,qminus),np.subtract(rplus,rminus)))

def continuous_samples(scores,labels,key):
    layer=LAYERS.index(key['layer']) if key['layer'] in LAYERS else None
    family=key['family'];dose=key['dose'];kind=key.get('kind')
    if family=='D':v=d_samples(scores,labels,layer,dose)
    elif family=='layer_difference':v=np.subtract(d_samples(scores,labels,1,dose),d_samples(scores,labels,0,dose))
    elif family=='signed_contrast':
        v=np.multiply((1-2*np.asarray(labels,dtype=np.int8))[:,None],np.subtract(scores[:,:,layer,condition(kind,dose,1)],scores[:,:,layer,condition(kind,dose,-1)]))
    elif family=='versus_natural':
        v=np.multiply((1-2*np.asarray(labels,dtype=np.int8))[:,None],np.subtract(scores[:,:,layer,condition(kind,dose,key['sign'])],scores[:,:,layer,0]))
    else:raise ValueError('continuous family')
    mask,den=mask_and_denominator(labels,key['stratum'])
    return np.multiply(v,mask),den

def count_vectors(scores,labels):
    # [layer,condition,stratum,group,(FP,Nreal,FN,Ngenerated,flips)] all exact int32.
    labels=np.asarray(labels,dtype=np.int8);n=len(labels);result=np.empty((2,11,3,n,5),dtype=np.int32)
    y=labels[:,None];pred=scores>0
    for li in range(2):
        natural=pred[:,:,li,0]
        for ci in range(11):
            current=pred[:,:,li,ci]
            for si,st in enumerate(STRATA):
                mask,_=mask_and_denominator(labels,st);real=mask & (y==0);gen=mask & (y==1)
                result[li,ci,si,:,0]=np.sum(current&real,axis=1,dtype=np.int32)
                result[li,ci,si,:,1]=np.sum(real,axis=1,dtype=np.int32)
                result[li,ci,si,:,2]=np.sum((~current)&gen,axis=1,dtype=np.int32)
                result[li,ci,si,:,3]=np.sum(gen,axis=1,dtype=np.int32)
                result[li,ci,si,:,4]=np.sum((current!=natural)&mask,axis=1,dtype=np.int32)
    return result

def rate(counts,metric,natural=None):
    counts=np.asarray(counts);fp,nr,fn,ng,flips=np.moveaxis(counts,-1,0)
    if np.any(nr<=0) or np.any(ng<=0):raise ValueError('zero class denominator')
    fpr=np.asarray(fp,dtype=np.float64)/nr;fnr=np.asarray(fn,dtype=np.float64)/ng
    if metric=='FPR':return fpr
    if metric=='FNR':return fnr
    if metric=='BER':return (fpr+fnr)*0.5
    if metric=='flip_rate':return np.asarray(flips,dtype=np.float64)/(nr+ng)
    if metric=='BER_difference':
        if natural is None:raise ValueError('natural counts required')
        return (fpr+fnr)*0.5-rate(natural,'BER')
    raise ValueError('metric')

def percentile(draws,p):
    x=np.sort(np.asarray(draws,dtype=np.float64));h=(len(x)-1)*p;j=int(np.floor(h));g=h-j
    return float((1-g)*x[j]+g*x[min(j+1,len(x)-1)])
