"""Artificial-only routing check for new natural h and matched Q actual norm."""
import hashlib,json,pathlib,tempfile
import numpy as np
import main_cpu

class Old:
    def params(self,p,prefix=None):
        return {'w':np.r_[1.,np.zeros(2047)],'b':0.}
    def project(self,rows,z):
        out=z.copy();out[:3]=0.;return out,3,np.ones(3)
    def expand(self,bits):return (np.asarray(bits,dtype=np.uint32)<<16).view(np.float32).astype(np.float64)

calls=[]
def search(h,nominal,weights,sigma,target,kind,grid,values,reference=None):
    qnorm=float(h[0]);calls.append((kind,qnorm,None if reference is None else float(reference),np.array(nominal,copy=True)))
    final={'valid':True,'pass':True,'actual_norm':qnorm,'q':[0.,0.,0.],'state_norm':10.,'nominal_norm':1.,'ratio':1.,'cosine':1.,'gates':{'synthetic':True}}
    b=np.full(2048,0x3f80,dtype='<u2')
    return {'bits':b,'initial':b.copy(),'initial_state':final,'final':final,'termination':'pass','trace':[]}

def run():
    with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent) as name:
        d=pathlib.Path(name);root=d/'project'; out=d/'out';(root/'runs/conflict_intervention/window-producer').mkdir(parents=True);out.mkdir()
        q=np.ones((1,3,2,2048),dtype='<f8');np.save(root/'runs/conflict_intervention/window-producer/q-vectors.npy',q)
        natural=np.zeros((1,1,2,3,2048),dtype='<u2');natural[0,0,0,:,:]=0x3f80;natural[0,0,1,:,:]=0x4000;np.save(d/'natural.npy',natural)
        np.lib.format.open_memmap(out/'main-candidate-bits.npy',mode='w+',dtype='<u2',shape=(1,1,1,2,2,2,2,2048)).flush()
        np.lib.format.open_memmap(out/'main-q-vectors.npy',mode='w+',dtype='<f8',shape=(1,2,2,2048)).flush()
        np.lib.format.open_memmap(out/'main-random-directions.npy',mode='w+',dtype='<f8',shape=(1,1,2048)).flush()
        previous_old,previous_search=main_cpu.old,main_cpu.k.search;main_cpu.old=lambda root:Old();main_cpu.k.search=search
        try:
            unit={'model_id':'toy','layer':'L8','source_probe':{'path':'s'},'assertion_probe':{'path':'a'},'conflict_probe':{'path':'c'}}
            result=main_cpu.unit_job((0,unit,{'sigma':[1.,1.,1.],'projection_rank':3},[{'source_group_id':'fake','label':0}],str(d/'natural.npy'),str(out),1,'new-natural-lock',str(root)))
        finally:main_cpu.old,main_cpu.k.search=previous_old,previous_search
        assert result['rows']==16 and result['failures']==0
        rows=[json.loads(x) for x in (out/'candidate-unit-00.jsonl').read_text().splitlines()];controls=[json.loads(x) for x in (out/'control-unit-00.jsonl').read_text().splitlines()]
        assert len(rows)==16 and len(controls)==4
        direction=np.load(out/'main-random-directions.npy')[0,0]
        for row in rows:
            expected_norm=1. if row['recipient_view']=='REAL' else 2.
            if row['kind']=='random':
                expected=np.multiply(np.multiply(np.float64(row['sign']),np.float64(expected_norm)),direction)
                assert row['q_target']==expected_norm and row['nominal_ref']['sha256_float64']==hashlib.sha256(np.asarray(expected,dtype='<f8').tobytes()).hexdigest()
            assert row['source_lock']['sha256']=='new-natural-lock'
        assert [x['source_ref']['index'][2] for x in controls]==[0,1,1,0]
        assert all(a[2]==a[1] for a in calls if a[0]=='random')
        print(json.dumps({'status':'pass','candidate_rows':len(rows),'controls':len(controls),'new_h_and_q_actual_norm':'pass','new_donor_reference':'pass'}))
if __name__=='__main__':run()
