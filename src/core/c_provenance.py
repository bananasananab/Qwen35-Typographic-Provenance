"""Record v05 C evidence provenance and compare v05/new stable fields; does not admit a run."""
import argparse
from pathlib import Path
from fingerprint import stable_hash
from score_helpers import sha, load_json, write_json_new

CORE=('train.py','model.py','schedule.py','render.py','render_views.py','score_core.py')

def record(old_fingerprint, new_fingerprint, old_package, new_package, evidence, out):
    old_package=Path(old_package); new_package=Path(new_package)
    fingerprints=[]; manifests=[]
    for fp_path, package in ((old_fingerprint,old_package),(new_fingerprint,new_package)):
        fp=load_json(fp_path); stable=fp['stable']
        if fp['stable_sha256'] != stable_hash(stable): raise ValueError('Fingerprint hash invalid')
        manifest_path=package/'package-manifest.json'; manifest=load_json(manifest_path)
        if stable['package_manifest_sha256'] != sha(manifest_path): raise ValueError('Fingerprint package mismatch')
        for name in CORE:
            if manifest[name] != sha(package/name): raise ValueError('Core file mismatch: '+name)
        fingerprints.append(fp); manifests.append(manifest)
    if any(manifests[0][name]!=manifests[1][name] for name in CORE): raise ValueError('Core differs from v05')
    left,right=(dict(f['stable']) for f in fingerprints)
    left.pop('package_manifest_sha256'); right.pop('package_manifest_sha256')
    differences={k:{'v05':left.get(k),'candidate':right.get(k)} for k in sorted(left.keys()|right.keys()) if k not in left or k not in right or left[k]!=right[k]}
    if not evidence: raise ValueError('C evidence required')
    refs=[{'path':str(Path(p).resolve()),'sha256':sha(p)} for p in evidence]
    write_json_new(out,{'status':'provenance-only; not an approval','v05_fingerprint':{'path':str(Path(old_fingerprint).resolve()),'sha256':sha(old_fingerprint),'stable_sha256':fingerprints[0]['stable_sha256'],'package_sha256':sha(old_package/'package-manifest.json')},'candidate_fingerprint':{'path':str(Path(new_fingerprint).resolve()),'sha256':sha(new_fingerprint),'stable_sha256':fingerprints[1]['stable_sha256'],'package_sha256':sha(new_package/'package-manifest.json')},'non_package_stable_fields_equal':not differences,'non_package_stable_field_differences':differences,'core_sha256':{name:manifests[0][name] for name in CORE},'c_evidence':refs})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('old-fingerprint','new-fingerprint','old-package','new-package','out'): p.add_argument('--'+key,required=True)
    p.add_argument('--evidence',required=True,action='append')
    a=p.parse_args(); record(a.old_fingerprint,a.new_fingerprint,a.old_package,a.new_package,a.evidence,a.out)
if __name__=='__main__': main()
