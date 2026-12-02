"""Add descriptive old-val natural L8 state ranges to fixed calibration v01."""
import os
for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from causal_calibration import IDS, checked, reference

V01_SHA = 'cfe9689bf7a6ccc9f06da95d6c923cb1ce9735275181b50c5c5b916fcc4c7ffd'
ASSERTION_VIEWS = [f'{family}-assert-{direction}' for family in ('U1','U2','U4') for direction in ('real','generated')]


def profile_array(array):
    if array.shape != (27500,3,2048) or array.dtype.str != '<u2':
        raise ValueError('invalid old-val feature cache')
    norms = np.empty(7000,dtype=np.float64)
    for start in range(0,7000,256):
        bits = np.asarray(array[start:min(start+256,7000),0], dtype=np.uint16).astype(np.uint32) << 16
        states = bits.view(np.float32).astype(np.float64)
        norms[start:start+len(states)] = np.sqrt(np.sum(states*states,axis=1))
    if not np.isfinite(norms).all(): raise ValueError('nonfinite natural state')
    index = np.arange(7000)
    def quantiles(values):
        return [float(x) for x in np.quantile(values,[.01,.99],method='linear')]
    result = {}
    for name, mask, views in (('clean',index % 7 == 0,['clean']),('assertion',index % 7 != 0,ASSERTION_VIEWS)):
        selected = norms[mask]
        result[name] = {'count':len(selected),'views':views,'written_norm':quantiles(selected),
                        'written_rms':quantiles(selected / np.sqrt(2048.))}
    return result


def profile_model(job):
    mid, ref = job
    actual = checked(ref['path'], ref['sha256'])
    if actual['bytes'] != ref['bytes']: raise ValueError('feature cache length mismatch')
    array = np.load(ref['path'],mmap_mode='r',allow_pickle=False)
    return mid, profile_array(array)


def build(v01, out):
    v01, out = Path(v01), Path(out)
    previous = checked(v01,V01_SHA)
    if out.exists(): raise FileExistsError(out)
    base=json.loads(v01.read_text(encoding='utf8'))
    if base.get('schema') != 'readout-causal-calibration-v01' or list(base['models']) != list(IDS) or base.get('old_confirmatory_stop_lifted') is not False:
        raise ValueError('invalid fixed calibration')
    if np.__version__ != base['numpy_version']:
        raise ValueError('NumPy version mismatch')
    jobs=[(mid,base['models'][mid]['language']) for mid in IDS]
    with ProcessPoolExecutor(max_workers=8) as pool:
        profiles=dict(pool.map(profile_model,jobs))
    base['sources']['previous_calibration'] = previous
    base['natural_l8_reference'] = {'rows':'old val indices 0 through 6999 only',
        'quantile_method':'numpy linear q01 and q99', 'site':'layer-8',
        'meaning':'Natural old-val recipient-state distributions, not interventions or a manifold-membership test; no neutral or covered state is synthesized.',
        'category_mapping':{'A':'assertion','Z':'assertion','N':'assertion','S':'clean','SZ':'clean'},
        'selection_or_tuning':False}
    for mid in IDS:
        profile=profiles[mid]
        base['models'][mid]['natural_l8_profile']=profile
        base['models'][mid]['old_val_ranges']={category:{k:profile[source][k] for k in ('written_norm','written_rms')}
            for category,source in (('A','assertion'),('Z','assertion'),('N','assertion'),('S','clean'),('SZ','clean'))}
    with out.open('x',encoding='utf8') as f:
        json.dump(base,f,indent=2,allow_nan=False)
        f.write('\n')
    return reference(out)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v01',required=True); parser.add_argument('--out',required=True)
    args=parser.parse_args()
    print(json.dumps(build(args.v01,args.out)))
