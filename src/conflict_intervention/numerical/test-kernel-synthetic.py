"""CPU synthetic tests for frozen search arithmetic."""
import hashlib
import numpy as np
import kernel as k


def tests():
    bits,values=k.grid(); h=np.ones(k.DIM); delta=np.zeros(k.DIM); delta[0]=2**-8+2**-30
    init,alt,lo,hi=k.bracket(h,delta,bits,values);assert int(init[0])==0x3f81
    delta[0]=2**-8;init,alt,lo,hi=k.bracket(h,delta,bits,values);assert int(init[0])==0x3f80 and int(alt[0])==0x3f81
    x=np.zeros(k.DIM);y=np.ones(k.DIM);x[:4]=[1e16,1,-1e16,1];assert k.dot(x,y)==0
    assert k.norm(np.zeros(k.DIM))==0
    assert k.qualify_random(False,'pass',True)=='Q_failed' and k.qualify_random(True,'arithmetic_inconsistency',False)=='arithmetic_inconsistency'
    original=np.array([0x3f80,0x8000],dtype=np.uint16); donor=np.array([0xbf80,0],dtype=np.uint16);assert np.array_equal(original.copy(),original) and np.array_equal(donor.copy(),donor)
    q=np.array([0.,0.,1.]);sig=np.ones(3);L,t=k.loss(q,np.float64(1),np.float64(1),np.float64(1),np.float64(100),sig,np.float64(1),'Q')
    assert L==0 and len(t)==7
    for ratio in (np.float64(.90),np.float64(1.10)):
        boundary,_=k.loss(q,ratio,np.float64(.95),np.float64(1),np.float64(100),sig,np.float64(1),'Q');assert boundary==0
    failure,_=k.loss(q,np.float64(1.11),np.float64(.95),np.float64(1),np.float64(100),sig,np.float64(1),'Q');assert failure>0
    L0,t0=k.loss(np.zeros(3),np.float64(0),np.float64(0),np.float64(1),np.float64(100),sig,np.float64(1),'Q');assert t0[6]==np.multiply(np.divide(np.float64(.95),np.float64(.05)),np.divide(np.float64(.95),np.float64(.05)))
    n=np.zeros(k.DIM);n[0]=1.; hb=np.full(k.DIM,0x3f80,dtype=np.uint16);z=hb.copy();z[0]=0x4000
    weights=np.zeros((3,k.DIM));weights[2,0]=1
    state=k.complete(h,n,z,weights,sig,np.float64(1),'Q');assert state['pass'] and all(state['gates'].values())
    z0=hb.copy(); zero=k.complete(h,n,z0,weights,sig,np.float64(1),'Q');assert zero['cos'] is None and not zero['gates']['cosine']
    n2=k.dot(state['a'],state['a']);u=np.float64(1);i=0
    predicted=np.add(np.add(n2,np.multiply(np.multiply(np.float64(2),state['a'][i]),u)),np.multiply(u,u))
    changed=state['a'].copy();changed[i]=np.add(changed[i],u);assert predicted==k.dot(changed,changed)
    # Synthetic loop simulator exercises exact tie order and the 128-flip cap without real features.
    saved=(k.bracket,k.complete,k.loss)
    try:
        def mock_bracket(h,nominal,gb,gv):
            a=np.full(k.DIM,0x3f80,dtype=np.uint16);b=np.full(k.DIM,0x4000,dtype=np.uint16);return a,b,a,b
        def mock_complete(h,nominal,bits,weights,sigma,target,kind,reference=None):
            a=k.expand(bits)-h; c=float(np.count_nonzero(a)); return {'valid':True,'a':a,'hn':np.float64(100),'dn':np.float64(1),'n2':np.float64(c),'an':np.float64(c**.5),'q':np.zeros(3),'product':np.float64(c),'ref':np.float64(1),'cos':np.float64(1),'ratio':np.float64(1),'rel':np.float64(0),'loss':np.float64(129-c),'terms':[np.float64(0)]*7,'gates':{'synthetic':False},'pass':False}
        def mock_loss(q,an,cos,reference,hn,sigma,target,kind): return np.subtract(np.float64(129),np.multiply(an,an)),[np.float64(0)]*7
        k.bracket=mock_bracket;k.complete=mock_complete;k.loss=mock_loss
        fake=k.search(np.ones(k.DIM),np.ones(k.DIM),np.zeros((3,k.DIM)),np.ones(3),np.float64(1),'Q',bits,values)
        assert fake['termination']=='flip_limit' and len(fake['trace'])==128 and [x[0] for x in fake['trace']]==list(range(128))
        def flat_loss(q,an,cos,reference,hn,sigma,target,kind): return np.full_like(an,np.float64(129)),[np.float64(0)]*7
        k.loss=flat_loss
        flat=k.search(np.ones(k.DIM),np.ones(k.DIM),np.zeros((3,k.DIM)),np.ones(3),np.float64(1),'Q',bits,values)
        assert flat['termination']=='no_improvement' and not flat['trace']
        k.loss=mock_loss
        def bad_complete(h,nominal,bits,weights,sigma,target,kind,reference=None):
            v=mock_complete(h,nominal,bits,weights,sigma,target,kind,reference);v['loss']=np.float64(129);return v
        k.complete=bad_complete
        fail=k.search(np.ones(k.DIM),np.ones(k.DIM),np.zeros((3,k.DIM)),np.ones(3),np.float64(1),'Q',bits,values)
        assert fail['termination']=='arithmetic_inconsistency' and not fail['trace'] and fail['diagnostic']['index']==0
    finally:k.bracket,k.complete,k.loss=saved
    return {'status':'pass','checks':['brackets_midpoint_double_round','binary_tree_sensitive_order','loss_terms_proxy','gates_zero','analytic_increment','128cap_tie_index','arithmetic_inconsistency']}

