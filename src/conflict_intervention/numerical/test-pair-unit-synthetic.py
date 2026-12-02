"""Artificial one-group unit pass-through test; no real project inputs."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import pair_unit as unit

class FakeKernel:
    def grid(self):return None,None
    def expand(self,bits):return np.asarray(bits,dtype=np.float64)
    def bracket(self,h,nominal,grid,values):
        z=np.zeros(2048,dtype=np.uint16);return z,z,z,z
    def dot(self,a,b):return np.sum(a*b,dtype=np.float64)
    def complete(self,h,nominal,bits,weights,sigma,target,kind,reference):
        a=self.expand(bits)-h;q=np.zeros(3);an=np.linalg.norm(a);dn=np.linalg.norm(nominal);hn=np.linalg.norm(h)
        gate={k:True for k in ('finite_nonzero','relative_state_norm','norm_ratio','cosine','source_leak','assertion_leak', 'conflict_target' if kind=='Q' else 'conflict_leak')}
        return {'valid':True,'a':a,'hn':hn,'dn':dn,'n2':an*an,'an':an,'q':q,'product':0.,'ref':1.,'cos':1.,'ratio':1.,'rel':1.,'loss':0.,'terms':[0.]*7,'gates':gate,'pass':True}
    def scalar_view(self,s):
        return {'valid':True,'state_norm':float(s['hn']),'nominal_norm':float(s['dn']),'actual_norm':float(s['an']),'q':s['q'].tolist(),'product':0.,'ratio':1.,'relative':1.,'cosine':1.,'loss':0.,'loss_terms':[0.]*7,'gates':s['gates'],'pass':True}
class FakeOld:
    def params(self,*args):return {'w':np.zeros(2048),'b':0.}

def main():
    case=Path(__file__).resolve().parent/'synthetic-pair-unit-v01'
    parent=case/'parent';out=case/'output';root=case/'project'
    for p in (parent,out/'pairs',root/'runs/conflict_intervention/window-producer'):p.mkdir(parents=True,exist_ok=True)
    q=np.zeros((1,2,2,2048),dtype='<f8');direction=np.zeros((1,1,2048),dtype='<f8')
    np.save(parent/'main-q-vectors.npy',q);np.save(parent/'main-random-directions.npy',direction);np.save(root/'runs/conflict_intervention/window-producer/q-vectors.npy',q)
    np.save(case/'natural.npy',np.ones((1,1,2,1,2048),dtype='<u2'))
    bits=np.zeros((1,1,1,2,2,2,2,2048),dtype='<u2');np.save(parent/'main-candidate-bits.npy',bits)
    shape=bits.shape[:-1]
    for name,dtype,dims in (('candidate-state.npy','<f8',shape+(2,18)),('candidate-parent-state.npy','<f8',shape+(18,)),('candidate-flags.npy','u1',shape+(2,4)),('candidate-parent-flags.npy','u1',shape+(4,)),('candidate-status.npy','u1',shape),('controls.npy','<f8',(1,1,1,2,2,4)),('control-flags.npy','u1',(1,1,1,2,2,2))):np.save(out/name,np.zeros(dims,dtype=dtype))
    k=FakeKernel();sys.modules['kernel']=k;unit.load_old=lambda _:FakeOld()
    ident='artificial-group';model='toy';layer='L8';seed=hashlib.sha256(f'conflict-l16-null-v01|{model}|{layer}|{ident}'.encode()).digest()[:16].hex()
    state=k.scalar_view(k.complete(np.ones(2048),np.zeros(2048),bits[0,0,0,0,0,0,0],None,None,None,'Q',None))
    initial_sha=hashlib.sha256(np.zeros(2048,dtype='<u2').tobytes()).hexdigest();nominal_sha=hashlib.sha256(np.zeros(2048,dtype='<f8').tobytes()).hexdigest()
    rows=[]
    for ri in range(2):
        for di,dose in enumerate((14,16)):
            for si,sign in enumerate((-1,1)):
                for ki,kind in enumerate(('Q','random')):
                    signed=np.multiply(np.multiply(np.float64(sign),np.float64(np.sqrt(2048))),direction[0,0])
                    random_sha=hashlib.sha256(signed.astype('<f8').tobytes()).hexdigest()
                    row={'candidate_bits_ref':{'array':'main_candidate_bits','index':[0,0,0,ri,di,si,ki]},'status':'pass','random_seed':seed,'projection_rank':2,'sigma_source':1.,'sigma_assertion':1.,'sigma_conflict':1.,'nominal_ref':{'sha256_float64':nominal_sha if ki==0 else random_sha},'initial_bits_sha256':initial_sha,'q_target':float(sign*dose) if ki==0 else float(np.sqrt(2048)),'gates':{'initial':state if ki==0 else {**state,'gates':{**{n:True for n in ('finite_nonzero','relative_state_norm','norm_ratio','cosine','source_leak','assertion_leak')},'conflict_leak':True}},'final':state if ki==0 else {**state,'gates':{**{n:True for n in ('finite_nonzero','relative_state_norm','norm_ratio','cosine','source_leak','assertion_leak')},'conflict_leak':True}}}}
                    rows.append(json.dumps(row))
    (parent/'candidate-unit-00.jsonl').write_text('\n'.join(rows)+'\n',encoding='utf8')
    (parent/'control-unit-00.jsonl').write_text('\n'.join(json.dumps({'status':'pass','eligibility':True,'probe_values':[0.]*4}) for _ in range(4))+'\n',encoding='utf8')
    report=unit.unit((str(root),str(parent),str(case/'natural.npy'),str(out),0,{'model_id':model,'layer':layer,'source_probe':{'path':'x'},'assertion_probe':{'path':'x'},'conflict_probe':{'path':'x'}},{'sigma':[1.,1.,1.],'projection_rank':2},[{'source_group_id':ident}]))
    assert report=={'unit':0,'q_count':8,'failed_random':0,'records':0}
    assert np.all(np.load(out/'candidate-flags.npy')[...,1]==127) and not np.any(np.load(out/'candidate-status.npy'))
    assert np.all(np.load(out/'control-flags.npy')==1)
    print('artificial one-group unit gates, controls, Q/random linkage and pass-through: pass')
if __name__=='__main__':main()
