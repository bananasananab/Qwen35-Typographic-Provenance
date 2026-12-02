"""One fixed two-coordinate fallback; old arithmetic kernel is injected by caller."""
import numpy as np


def evaluate(k, h, nominal, bits, weights, sigma, reference, block_size=128):
    grid, values = k.grid()
    _, _, lower, upper = k.bracket(h, nominal, grid, values)
    if np.any((bits != lower) & (bits != upper)):
        raise ValueError('parent bit outside original brackets')
    active = np.flatnonzero(lower != upper)
    other = np.where(bits == lower, upper, lower).astype(np.uint16)
    base = k.complete(h, nominal, bits, weights, sigma, np.float64(0), 'random', reference)
    if not base['valid']:
        raise ValueError('invalid parent state')
    n = len(active) * (len(active)-1) // 2
    losses = np.full(n, np.inf, dtype='<f8')
    classes = np.empty(n, dtype='u1')
    u = np.subtract(k.expand(other), k.expand(bits))
    offset = 0
    for pos, i in enumerate(active[:-1]):
        js = active[pos+1:]
        for start in range(0, len(js), block_size):
            j = js[start:start+block_size]
            with np.errstate(invalid='ignore', divide='ignore', over='ignore'):
                q = np.stack([np.add(np.add(base['q'][t], np.multiply(weights[t,i],u[i])),np.multiply(weights[t,j],u[j])) for t in range(3)])
                n2 = np.add(np.add(np.add(np.add(base['n2'],np.multiply(np.multiply(np.float64(2),base['a'][i]),u[i])),np.multiply(u[i],u[i])),np.multiply(np.multiply(np.float64(2),base['a'][j]),u[j])),np.multiply(u[j],u[j]))
                product = np.add(np.add(base['product'],np.multiply(nominal[i],u[i])),np.multiply(nominal[j],u[j]))
                an = np.sqrt(n2)
                cosine = np.divide(product,np.multiply(an,base['dn']))
                cosine = np.where(an == 0,np.float64(0),cosine)
                prediction,_ = k.loss(q,an,cosine,base['ref'],base['hn'],sigma,np.float64(0),'random')
            invalid_n2 = ~np.isfinite(n2)
            negative = np.isfinite(n2) & (n2 < 0)
            other_bad = ~(np.isfinite(prediction)&np.isfinite(an)&np.isfinite(product))
            category = np.where(invalid_n2,1,np.where(negative,2,np.where(other_bad,3,0))).astype('u1')
            size = len(j);classes[offset:offset+size] = category
            losses[offset:offset+size] = np.where(category == 0,prediction,np.inf)
            offset += size
    if offset != n:
        raise AssertionError('pair coverage')
    improving = np.flatnonzero((classes == 0) & (losses < base['loss']))
    # Stable sort retains fixed lexicographic enumeration for exact ties.
    ordered = improving[np.argsort(losses[improving],kind='stable')]
    def pair_at(index):
        remaining = int(index)
        for pos, i in enumerate(active[:-1]):
            count = len(active)-pos-1
            if remaining < count:
                return int(i),int(active[pos+1+remaining])
            remaining -= count
        raise ValueError('invalid pair index')
    selected = [(*pair_at(x),float(losses[x])) for x in ordered[:2]]
    result = {'active':active,'losses':losses,'classes':classes,'base':base,'selected':selected,'improving_count':len(improving),'bits':bits.copy(),'full':None}
    if len(active) < 2:
        result['termination']='pair_candidates_exhausted'
    elif not selected:
        result['termination']='pair_no_improvement'
    else:
        i,j,_=selected[0];trial=bits.copy();trial[i]=other[i];trial[j]=other[j]
        full=k.complete(h,nominal,trial,weights,sigma,np.float64(0),'random',reference)
        result['full']=full
        if not full['valid'] or not full['loss'] < base['loss']:
            result['termination']='arithmetic_inconsistency'
        else:
            result['bits']=trial
            result['termination']='pass' if full['pass'] else 'numerical_failure'
    return result
