import numpy as np

def auc_count2(score,target,weight):
 order=np.argsort(score,kind='stable'); score=np.asarray(score)[order]; target=np.asarray(target,dtype=bool)[order]; weight=np.asarray(weight,dtype=np.int64)[order]
 starts=np.r_[0,np.flatnonzero(score[1:]!=score[:-1])+1]; p=np.add.reduceat(weight*target,starts); n=np.add.reduceat(weight*(~target),starts)
 return int(np.sum(p*(2*np.cumsum(n)-n),dtype=np.int64)), int(2*p.sum()*n.sum())

def weighted_median(x,w):
 order=np.argsort(x,kind='stable'); x=np.asarray(x)[order]; w=np.asarray(w)[order]; cum=np.cumsum(w); half=cum[-1]/2; i=np.searchsorted(cum,half)
 if cum[i]==half: return float((x[i]+x[i+1])/2)
 return float(x[i])

def wls(q,m,z,w):
 # z columns: source, U2, U4, rS, rA, product, clean margin
 w=np.asarray(w,dtype=float); q=np.asarray(q,dtype=float); m=np.asarray(m,dtype=float); z=np.asarray(z,dtype=float).copy(); total=w.sum()
 def standard(a):
  mean=np.sum(w*a)/total; sd=np.sqrt(np.sum(w*(a-mean)**2)/total)
  return None if sd==0 else (a-mean)/sd
 q=standard(q); m=standard(m)
 if q is None or m is None: return None,'zero variance target'
 for j in range(3,7):
  v=standard(z[:,j])
  if v is None: return None,'zero variance covariate'
  z[:,j]=v
 Z=np.column_stack((np.ones(len(w)),z)); root=np.sqrt(w); D=root[:,None]*Z
 beta,res,rank,s=np.linalg.lstsq(D,root[:,None]*np.column_stack((q,m)),rcond=1e-12)
 if rank<8: return None,'rank deficient'
 e=np.column_stack((q,m))-Z@beta; a=np.sum(w*e[:,0]**2)/total; b=np.sum(w*e[:,1]**2)/total
 if min(a,b)<=1e-12: return None,'residual variance'
 return float(np.sum(w*e[:,0]*e[:,1])/total/np.sqrt(a*b)),None
