"""Frozen binary64 arithmetic and monotone one-flip BF16 search."""
import numpy as np

DIM=2048

def dot(x,y):
    v=np.multiply(x,y)
    for _ in range(11): v=np.add(v[...,0::2],v[...,1::2])
    return v[...,0]

def norm(x): return np.sqrt(dot(x,x))

def grid():
    b=np.concatenate((np.arange(0,0x7f80,dtype=np.uint16),np.arange(0x8001,0xff80,dtype=np.uint16)))
    values=(b.astype(np.uint32)<<16).view(np.float32).astype(np.float64)
    order=np.argsort(values,kind='stable')
    return b[order],values[order]

def expand(bits): return (np.asarray(bits,dtype=np.uint32)<<16).view(np.float32).astype(np.float64)

def bracket(h,delta,grid_bits,values):
    # TwoSum provides the exact residual of h + delta for midpoint decisions.
    with np.errstate(over='ignore',invalid='ignore'):
        s=np.add(h,delta); tmp=np.subtract(s,h); error=np.add(np.subtract(h,np.subtract(s,tmp)),np.subtract(delta,tmp))
    if not np.isfinite(s).all(): raise ValueError('outside_finite_grid')
    pos=np.searchsorted(values,s,side='left'); lo=np.clip(pos-1,0,len(values)-1); hi=np.clip(pos,0,len(values)-1)
    # At an exact representable centre both brackets must equal that value.
    exact=(s==values[hi])&(error==0); lo=np.where(exact,hi,lo)
    if np.any((s<values[0])|((s==values[0])&(error<0))) or np.any((s>values[-1])|((s==values[-1])&(error>0))):
        raise ValueError('outside_finite_grid')
    # If rounded sum is a grid value but exact centre is just above it, use next grid point.
    above=(s==values[hi])&(error>0); lo=np.where(above,hi,lo); hi=np.where(above,np.minimum(hi+1,len(values)-1),hi)
    midpoint=np.multiply(np.add(values[lo],values[hi]),np.float64(.5))
    choose_hi=(s>midpoint)|((s==midpoint)&(error>0))
    lower=grid_bits[lo]; upper=grid_bits[hi]; initial=np.where(choose_hi,upper,lower).astype(np.uint16)
    return initial,np.where(choose_hi,lower,upper).astype(np.uint16),lower,upper

def sqpos(v):
    z=np.maximum(v,np.float64(0));return np.multiply(z,z)

def loss(qs,norm_a,cos,reference,hn,sigma,target,kind):
    ratio=np.divide(norm_a,reference)
    if kind=='Q':
        qerr=np.abs(np.subtract(qs[2],target))
        terms=[sqpos(np.subtract(np.divide(qerr,np.multiply(np.float64(.02),np.abs(target))),np.float64(1))),
               sqpos(np.subtract(np.divide(np.abs(qs[0]),np.multiply(np.float64(.02),sigma[0])),np.float64(1))),
               sqpos(np.subtract(np.divide(np.abs(qs[1]),np.multiply(np.float64(.02),sigma[1])),np.float64(1)))]
    else:
        terms=[sqpos(np.subtract(np.divide(np.abs(qs[i]),np.multiply(np.float64(.02),sigma[i])),np.float64(1))) for i in range(3)]
    terms.extend((sqpos(np.subtract(np.divide(norm_a,np.multiply(np.float64(.10),hn)),np.float64(1))),
                  sqpos(np.divide(np.subtract(np.float64(.90),ratio),np.float64(.10))),
                  sqpos(np.divide(np.subtract(ratio,np.float64(1.10)),np.float64(.10))),
                  sqpos(np.divide(np.subtract(np.float64(.95),cos),np.float64(.05)))))
    total=terms[0]
    for term in terms[1:]:total=np.add(total,term)
    return total,terms

def complete(h,nominal,bits,weights,sigma,target,kind,reference=None):
    a=np.subtract(expand(bits),h); hn=norm(h); dn=norm(nominal); n2=dot(a,a); an=np.sqrt(n2)
    q=np.array([dot(weights[i],a) for i in range(3)],dtype=np.float64); product=dot(a,nominal)
    ref=dn if kind=='Q' else np.float64(reference)
    if not np.isfinite([hn,dn,n2,an,*q,product,ref]).all() or hn<=0 or dn<=0 or ref<=0:
        return {'valid':False,'reason':'nonfinite_or_zero_reference'}
    cos=None if an==0 else np.divide(product,np.multiply(an,dn)); proxy=np.float64(0) if cos is None else cos
    L,terms=loss(q,an,proxy,ref,hn,sigma,target,kind)
    if not np.isfinite(L):return {'valid':False,'reason':'nonfinite_loss'}
    ratio=np.divide(an,ref); rel=np.divide(an,hn)
    gates={'finite_nonzero':bool(an>0),'relative_state_norm':bool(rel<=np.float64(.10)),
           'norm_ratio':bool(np.float64(.90)<=ratio<=np.float64(1.10)),
           'cosine':bool(cos is not None and cos>=np.float64(.95)),
           'source_leak':bool(np.abs(q[0])<=np.multiply(np.float64(.02),sigma[0])),
           'assertion_leak':bool(np.abs(q[1])<=np.multiply(np.float64(.02),sigma[1]))}
    if kind=='Q':gates['conflict_target']=bool(np.abs(np.subtract(q[2],target))<=np.multiply(np.float64(.02),np.abs(target)))
    else:gates['conflict_leak']=bool(np.abs(q[2])<=np.multiply(np.float64(.02),sigma[2]))
    return {'valid':True,'a':a,'hn':hn,'dn':dn,'n2':n2,'an':an,'q':q,'product':product,'ref':ref,'cos':cos,'ratio':ratio,'rel':rel,'loss':L,'terms':terms,'gates':gates,'pass':all(gates.values())}

def scalar_view(state):
    if not state.get('valid'):return {'valid':False,'reason':state['reason']}
    return {'valid':True,'state_norm':float(state['hn']),'nominal_norm':float(state['dn']),'actual_norm':float(state['an']),'q':[float(x) for x in state['q']],'product':float(state['product']),'ratio':float(state['ratio']),'relative':float(state['rel']),'cosine':None if state['cos'] is None else float(state['cos']),'search_cosine_proxy':0.0 if state['cos'] is None else None,'loss':float(state['loss']),'loss_terms':[float(x) for x in state['terms']],'gates':state['gates'],'pass':state['pass']}

def search(h,nominal,weights,sigma,target,kind,grid_bits,values,reference=None):
    bits,alternate,_,_=bracket(h,nominal,grid_bits,values)
    initial=bits.copy(); initial_state=complete(h,nominal,bits,weights,sigma,target,kind,reference)
    if not initial_state['valid']:return {'bits':bits,'initial':initial,'initial_state':scalar_view(initial_state),'final':scalar_view(initial_state),'termination':'unconstructible','trace':[],'invalid_candidates':0,'invalid_candidate_reasons':{'negative_n2':0,'nonfinite_n2':0,'nonfinite_other':0}}
    used=np.zeros(DIM,dtype=bool); trace=[]; invalid=0; invalid_reasons={'negative_n2':0,'nonfinite_n2':0,'nonfinite_other':0}; termination=None; diagnostic=None
    for step in range(129):
        state=complete(h,nominal,bits,weights,sigma,target,kind,reference)
        if not state['valid']:termination='arithmetic_inconsistency';break
        if state['pass']:termination='pass';break
        if step==128:termination='flip_limit';break
        available=(~used)&(bits!=alternate)
        if not np.any(available):termination='candidates_exhausted';break
        current=expand(bits); other=expand(alternate); u=np.subtract(other,current)
        q=np.stack([np.add(state['q'][j],np.multiply(weights[j],u)) for j in range(3)])
        n2=np.add(np.add(state['n2'],np.multiply(np.multiply(np.float64(2),state['a']),u)),np.multiply(u,u))
        product=np.add(state['product'],np.multiply(nominal,u))
        with np.errstate(invalid='ignore',divide='ignore',over='ignore'):
            an=np.sqrt(n2); den=np.multiply(an,state['dn']); cosine=np.divide(product,den); cosine=np.where(an==0,np.float64(0),cosine)
            predicted,_=loss(q,an,cosine,state['ref'],state['hn'],sigma,target,kind)
        valid=available & np.isfinite(n2)&(n2>=0)&np.isfinite(predicted)&np.isfinite(an)&np.isfinite(product)
        invalid+=int(np.count_nonzero(available & ~valid)); invalid_reasons['negative_n2']+=int(np.count_nonzero(available & np.isfinite(n2) & (n2<0))); invalid_reasons['nonfinite_n2']+=int(np.count_nonzero(available & ~np.isfinite(n2))); invalid_reasons['nonfinite_other']+=int(np.count_nonzero(available & np.isfinite(n2) & (n2>=0) & (~np.isfinite(predicted) | ~np.isfinite(an) | ~np.isfinite(product)))); good=valid & (predicted<state['loss'])
        if not np.any(good):termination='no_improvement';break
        minimum=np.min(predicted[good]); winner=int(np.flatnonzero(good & (predicted==minimum))[0])
        trial=bits.copy();trial[winner]=alternate[winner]; check=complete(h,nominal,trial,weights,sigma,target,kind,reference)
        if not check['valid'] or not check['loss']<state['loss']:
            termination='arithmetic_inconsistency';diagnostic={'index':winner,'candidate_bit':int(trial[winner]),'predicted_loss':float(predicted[winner]),'full_loss':float(check['loss']) if check.get('valid') else None,'current_loss':float(state['loss'])};break
        trace.append((winner,int(trial[winner]),float(predicted[winner]),float(check['loss'])));bits=trial;used[winner]=True
    final=complete(h,nominal,bits,weights,sigma,target,kind,reference)
    return {'bits':bits,'initial':initial,'initial_state':scalar_view(initial_state),'final':scalar_view(final),'termination':termination,'trace':trace,'invalid_candidates':invalid,'invalid_candidate_reasons':invalid_reasons,'diagnostic':diagnostic}


def qualify_random(qpass, termination, gate_pass):
    if not qpass:return 'Q_failed'
    if termination=='pass' and gate_pass:return 'pass'
    if termination=='arithmetic_inconsistency':return 'arithmetic_inconsistency'
    if termination=='unconstructible':return 'unconstructible'
    return 'fail'
