"""Serialization helpers for reviewed pair-stage payloads; no execution entry point."""
import hashlib
import json
from pathlib import Path
import numpy as np

GATES=('finite_nonzero','relative_state_norm','norm_ratio','cosine','source_leak','assertion_leak')

def digest_bytes(array,dtype):
    return hashlib.sha256(np.asarray(array,dtype=dtype).tobytes(order='C')).hexdigest()

def bits_hex(value):
    return np.asarray(value,dtype='<f8').tobytes().hex()

def state_fields(state,q_pass=True):
    if not state['valid']:
        raise ValueError('invalid state is outside frozen full dataset')
    scalar=state
    cosine=np.nan if scalar['cos'] is None else scalar['cos']
    values=[scalar['hn'],scalar['dn'],scalar['an'],*scalar['q'],scalar['product'],scalar['ratio'],scalar['rel'],cosine,scalar['loss'],*scalar['terms']]
    gates=scalar['gates'];names=GATES+(('conflict_target',) if 'conflict_target' in gates else ('conflict_leak',))
    mask=sum((int(gates[name])<<i) for i,name in enumerate(names))
    passed=bool(scalar['pass'])
    return np.asarray(values,dtype='<f8'),np.asarray([1,mask,passed,passed and q_pass],dtype='u1')

def write_pair(out,slot,index,result,parent_bits):
    out=Path(out);base=result['base'];selected=result['selected'];full=result['full']
    def selection(item):
        i,j,value=item
        return {'i':i,'j':j,'predicted_loss':value,'loss_bits_hex':bits_hex(value)}
    winner=selection(selected[0]) if selected else None
    runner=selection(selected[1]) if len(selected)>1 else None
    valid=np.flatnonzero(result['classes']==0)
    valid_minimum=None
    if len(valid):
        position=int(valid[np.argmin(result['losses'][valid])])
        remaining=position
        for pos,i in enumerate(result['active'][:-1]):
            count=len(result['active'])-pos-1
            if remaining<count:
                valid_minimum=selection((int(i),int(result['active'][pos+1+remaining]),float(result['losses'][position])))
                break
            remaining-=count
    diff=np.subtract(np.float64(runner['predicted_loss']),np.float64(winner['predicted_loss'])) if runner else None
    np.save(out/f'{slot:06d}.loss.npy',result['losses'],allow_pickle=False)
    np.save(out/f'{slot:06d}.class.npy',result['classes'],allow_pickle=False)
    _,baseflags=state_fields(base);final=full if result['termination'] in ('pass','numerical_failure') else base
    _,finalflags=state_fields(final);patch=None
    if result['termination'] in ('pass','numerical_failure'):
        i,j,_=selected[0];newbits=result['bits'];vector=f'{slot:06d}.vector.npy'
        if set(np.flatnonzero(parent_bits!=newbits))!={i,j}:raise ValueError('patch must change exactly winner coordinates')
        np.save(out/vector,np.asarray(newbits,dtype='<u2'),allow_pickle=False)
        patch={'i':i,'j':j,'old_bits':[int(parent_bits[i]),int(parent_bits[j])], 'new_bits':[int(newbits[i]),int(newbits[j])], 'base_vector_sha256':digest_bytes(parent_bits,'<u2'),'final_vector_sha256':digest_bytes(newbits,'<u2'),'final_vector_file':f'pairs/{vector}'}
    full_loss=float(full['loss']) if full is not None and full['valid'] else None
    full_values,full_flags=state_fields(full) if full is not None and full['valid'] else (None,None)
    full_state=None if full_values is None else [float(x) if np.isfinite(x) else None for x in full_values]
    return {'slot':int(slot),'index':[int(x) for x in index], 'active_coordinates':result['active'].tolist(),'pair_count':int(len(result['losses'])), 'valid_count':int(len(valid)), 'valid_minimum':valid_minimum,'improving_count':int(result['improving_count']), 'winner':winner,'runner_up':runner,'difference':None if diff is None else float(diff),'difference_bits_hex':None if diff is None else bits_hex(diff),'base_loss':float(base['loss']),'base_loss_bits_hex':bits_hex(base['loss']),'winner_full_valid':None if full is None else bool(full['valid']),'winner_full_reason':None if full is None or full['valid'] else 'invalid_full_state','winner_full_diagnostic':None if full is None or full['valid'] else full['reason'],'winner_full_state':full_state,'winner_full_state_na_reason':None if full_state is None or all(x is not None for x in full_state) else 'zero_actual_norm_cosine','winner_full_gate_mask':None if full_flags is None else int(full_flags[1]),'winner_full_loss':full_loss,'winner_full_loss_bits_hex':None if full_loss is None else bits_hex(full_loss),'winner_predicted_minus_full':None if full_loss is None else float(np.subtract(np.float64(winner['predicted_loss']),np.float64(full_loss))),'winner_difference_reason':None if full_loss is not None or full is None else 'invalid_full_state','termination':result['termination'],'base_gate_mask':int(baseflags[1]),'final_gate_mask':int(finalflags[1]),'patch':patch}

def virtual_hash(bits,patches):
    """Pure little-endian BF16 bytes in canonical slot order; fail on bad patch."""
    records={int(p['slot']):p for p in patches if p['patch'] is not None}
    if len(records)!=sum(p['patch'] is not None for p in patches):raise ValueError('duplicate patch slots')
    digest=hashlib.sha256();flat=bits.reshape((-1,bits.shape[-1]));used=set()
    for slot,base in enumerate(flat):
        row=records.get(slot)
        if row:
            p=row['patch'];actual=np.asarray(base,dtype='<u2').copy()
            if digest_bytes(actual,'<u2')!=p['base_vector_sha256'] or [int(actual[p['i']]),int(actual[p['j']])]!=p['old_bits']:raise ValueError('patch parent mismatch')
            actual[p['i']],actual[p['j']]=p['new_bits']
            if digest_bytes(actual,'<u2')!=p['final_vector_sha256']:raise ValueError('patch final mismatch')
            used.add(slot)
        else:actual=np.asarray(base,dtype='<u2')
        digest.update(actual.tobytes(order='C'))
    if used!=set(records):raise ValueError('out of range patch')
    return digest.hexdigest()
