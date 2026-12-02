"""Artificial cases only; no project candidate data are read."""
import concurrent.futures
import numpy as np
import pair

class Toy:
    def __init__(self, lower, upper, force_bad=False):
        self.lower=np.array(lower,dtype=np.uint16);self.upper=np.array(upper,dtype=np.uint16);self.force_bad=force_bad
    def grid(self):return None,None
    def bracket(self,h,nominal,grid,values):return self.lower,self.upper,self.lower,self.upper
    def expand(self,x):return np.asarray(x,dtype=np.float64)
    def loss(self,q,an,cos,ref,hn,sigma,target,kind):
        return np.square(q[0]),[]
    def complete(self,h,nominal,bits,weights,sigma,target,kind,reference):
        a=self.expand(bits)-h;q=weights@a;n2=np.dot(a,a);an=np.sqrt(n2);p=np.dot(a,nominal)
        loss=float(q[0]*q[0]);loss=2.0 if self.force_bad and np.array_equal(bits,[0,1,1]) else loss
        passed=loss==0
        gates={name:passed for name in ('finite_nonzero','relative_state_norm','norm_ratio','cosine','source_leak','assertion_leak','conflict_leak')}
        return {'valid':True,'a':a,'q':q,'n2':n2,'an':an,'product':p,'dn':float(np.linalg.norm(nominal)),'hn':1.,'ref':reference,'loss':loss,'pass':passed,'cos':1.,'ratio':1.,'rel':1.,'terms':[loss,0.,0.,0.,0.,0.,0.],'gates':gates}

def run(block):
    toy=Toy([0,0,1],[1,1,1]);h=np.zeros(3);nominal=np.ones(3);bits=np.array([1,0,1],dtype=np.uint16)
    weights=np.array([[2.,1.,-1.],[0,0,0],[0,0,0]])
    r=pair.evaluate(toy,h,nominal,bits,weights,np.ones(3),1.,block)
    assert r['termination']=='pass' and r['selected']==[(0,1,0.)] and r['bits'].tolist()==[0,1,1]
    return r['losses'].tolist(),r['classes'].tolist(),r['selected'],r['bits'].tolist()

def main():
    one=run(1)
    with concurrent.futures.ProcessPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(run,[1,128])) == [one,one]
    toy=Toy([0,0,1],[1,1,1],True);h=np.zeros(3);nominal=np.ones(3);bits=np.array([1,0,1],dtype=np.uint16);w=np.array([[2.,1.,-1.],[0,0,0],[0,0,0]])
    r=pair.evaluate(toy,h,nominal,bits,w,np.ones(3),1.)
    assert r['termination']=='arithmetic_inconsistency' and np.array_equal(r['bits'],bits)
    print('artificial two-coordinate, reversion, recompute-stop, 2-worker/chunk equivalence: pass')
if __name__=='__main__':main()

class InvalidToy(Toy):
    def loss(self,q,an,cos,ref,hn,sigma,target,kind):
        val=np.square(q[0]);return np.where(q[0]==0,np.nan,val),[]

class ZeroToy(Toy):
    def loss(self,q,an,cos,ref,hn,sigma,target,kind):
        assert np.all(np.isfinite(cos))
        assert np.any((an == 0) & (cos == 0))
        return np.square(q[0]),[]

class InvalidWinnerToy(Toy):
    def complete(self,h,nominal,bits,weights,sigma,target,kind,reference):
        if np.array_equal(bits,[0,1,1]):return {'valid':False,'reason':'synthetic_invalid_winner'}
        return super().complete(h,nominal,bits,weights,sigma,target,kind,reference)

class ZeroNormWinnerToy(Toy):
    def complete(self,h,nominal,bits,weights,sigma,target,kind,reference):
        s=super().complete(h,nominal,bits,weights,sigma,target,kind,reference)
        if np.array_equal(bits,[0,1,1]):
            s['an']=0.;s['cos']=None;s['pass']=False;s['gates']['finite_nonzero']=False
        return s

def extra():
    h=np.zeros(4);nom=np.ones(4);bits=np.array([1,0,0,1],dtype=np.uint16)
    weights=np.array([[2.,1.,1.,-1.],[0,0,0,0],[0,0,0,0]])
    r=pair.evaluate(Toy([0,0,0,1],[1,1,1,1]),h,nom,bits,weights,np.ones(3),1.,2)
    assert r['selected'][:2]==[(0,1,0.),(0,2,0.)]
    no=pair.evaluate(Toy([0,0,0,1],[1,1,1,1]),h,nom,bits,np.zeros((3,4)),np.ones(3),1.)
    assert no['termination']=='pair_no_improvement' and no['improving_count']==0
    ex=pair.evaluate(Toy([1,0,0,1],[1,1,0,1]),h,nom,bits,weights,np.ones(3),1.)
    assert ex['termination']=='pair_candidates_exhausted'
    bad=pair.evaluate(InvalidToy([0,0,0,1],[1,1,1,1]),h,nom,bits,weights,np.ones(3),1.)
    assert np.count_nonzero(bad['classes']==3)==2 and np.isposinf(bad['losses'][bad['classes']==3]).all()
    # Both active bits go to zero simultaneously, exercising n2=0 proxy.
    r=pair.evaluate(ZeroToy([0,0],[1,1]),np.zeros(2),np.ones(2),np.ones(2,dtype=np.uint16),np.array([[1.,1.],[0,0],[0,0]]),np.ones(3),1.)
    assert r['classes'].tolist()==[0]
    print('artificial tie, no improvement, exhausted, invalid and zero-cosine proxy: pass')

if __name__=='__main__':extra()

def payload_test():
    import hashlib,json
    from pathlib import Path
    import payload
    toy=Toy([0,0,1],[1,1,1]);h=np.zeros(3);nom=np.ones(3);bits=np.array([1,0,1],dtype=np.uint16)
    weights=np.array([[2.,1.,-1.],[0,0,0],[0,0,0]])
    result=pair.evaluate(toy,h,nom,bits,weights,np.ones(3),1.)
    directory=Path(__file__).resolve().parent/'synthetic-pair-output-v01';directory.mkdir(exist_ok=True)
    pairs=directory/'pairs';pairs.mkdir(exist_ok=True)
    record=payload.write_pair(pairs,0,(0,),result,bits)
    assert record['valid_minimum']==record['winner'] and record['winner_full_valid'] and record['patch'] is not None
    assert record['winner_full_reason'] is None and record['winner_full_diagnostic'] is None and len(record['winner_full_state'])==18
    virtual=payload.virtual_hash(bits.reshape((1,3)),[record])
    assert virtual==hashlib.sha256(np.asarray(result['bits'],dtype='<u2').tobytes()).hexdigest()
    assert np.load(pairs/'000000.vector.npy').tolist()==[0,1,1]
    bad=pair.evaluate(Toy([0,0,1],[1,1,1],True),h,nom,bits,weights,np.ones(3),1.)
    bad_record=payload.write_pair(pairs,1,(1,),bad,bits)
    assert bad_record['patch'] is None and bad_record['winner_full_valid'] and bad_record['winner_full_loss']==2.0 and bad_record['termination']=='arithmetic_inconsistency' and bad_record['winner_full_state'][10]==2.0
    zero=pair.evaluate(Toy([0,0,1],[1,1,1]),h,nom,bits,np.zeros((3,3)),np.ones(3),1.)
    zero_record=payload.write_pair(pairs,2,(2,),zero,bits)
    assert zero_record['winner'] is None and zero_record['valid_minimum'] is not None
    assert all(zero_record[x] is None for x in ('winner_full_valid','winner_full_reason','winner_full_diagnostic','winner_full_state','winner_full_state_na_reason','winner_full_gate_mask','winner_full_loss','winner_full_loss_bits_hex','winner_predicted_minus_full','winner_difference_reason','patch'))
    invalid=pair.evaluate(InvalidWinnerToy([0,0,1],[1,1,1]),h,nom,bits,weights,np.ones(3),1.)
    invalid_record=payload.write_pair(pairs,3,(3,),invalid,bits)
    assert invalid_record['patch'] is None and not invalid_record['winner_full_valid'] and invalid_record['winner_full_reason']=='invalid_full_state' and invalid_record['winner_full_diagnostic']=='synthetic_invalid_winner' and invalid_record['winner_full_state'] is None and invalid_record['winner_full_gate_mask'] is None and invalid_record['winner_difference_reason']=='invalid_full_state'
    zero_norm=pair.evaluate(ZeroNormWinnerToy([0,0,1],[1,1,1]),h,nom,bits,weights,np.ones(3),1.)
    zero_norm_record=payload.write_pair(pairs,4,(4,),zero_norm,bits)
    assert zero_norm_record['winner_full_valid'] and zero_norm_record['winner_full_state'][9] is None and zero_norm_record['winner_full_state_na_reason']=='zero_actual_norm_cosine'
    records=[record,bad_record,zero_record,invalid_record,zero_norm_record]
    encoded=json.dumps(records,allow_nan=False);decoded=json.loads(encoded)
    assert decoded==records and decoded[3]['winner_full_state'] is None
    (directory/'serialization-cases.json').write_text(encoded,encoding='utf8')
    print('schema v02 JSON: accepted, no winner, valid nondecrease, invalid, zero-cosine: pass')

if __name__=='__main__':payload_test()

def real_kernel_test():
    import importlib.util
    from pathlib import Path
    path=Path(__file__).resolve().with_name('kernel.py')
    spec=importlib.util.spec_from_file_location('own_locked_kernel',path);k=importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
    h=np.ones(2048);nominal=np.zeros(2048);nominal[:2]=[.002,.0038]
    weights=np.zeros((3,2048));sigma=np.ones(3)*100;grid,values=k.grid()
    bits,_,lower,upper=k.bracket(h,nominal,grid,values);bits[0]=upper[0];bits[1]=lower[1]
    result=pair.evaluate(k,h,nominal,bits,weights,sigma,np.float64(.0078125),1)
    assert len(result['active'])==2 and len(result['losses'])==1 and result['selected'][0][:2]==(0,1)
    assert result['termination'] in ('pass','numerical_failure') and result['full']['loss']<result['base']['loss']
    assert abs(result['selected'][0][2]-result['full']['loss'])<=1e-8
    print('artificial 2048-coordinate case using own locked arithmetic: pass')

if __name__=='__main__':real_kernel_test()
