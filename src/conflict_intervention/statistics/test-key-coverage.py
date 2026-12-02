"""Artificial key mapping checks against the frozen public 6760-key specification."""
import collections,json,pathlib
import core,driver
root=pathlib.Path(__file__).resolve().parents[3];keys=json.loads((root/'runs/conflict-gpu-resume-v01/keys-v02.json').read_text(encoding='utf-8-sig'))['keys']
lookup={(k['model'],driver.signature(k)):k['key_index'] for k in keys if k['family']!='classification'}
for k in keys:
    mids=driver.seeds(k['model'])
    assert all(m in core.NATURAL_MODELS for m in mids)
    if k['family']=='classification':
        assert k['layer'] in core.LAYERS and k['stratum'] in core.STRATA
        assert 0<=core.condition(k['kind'],k['dose'],k['sign'])<11
    else:
        assert all((m,driver.signature(k)) in lookup for m in mids),(k['key_id'],mids)
        assert k['stratum'] in ('00','01','10','11','H','I','J','all')
assert [k['key_index'] for k in keys if k['family']!='classification']==list(range(2626))
assert collections.Counter(k['family'] for k in keys)=={'D':364,'signed_contrast':728,'versus_natural':1456,'layer_difference':78,'classification':4134}
assert sum(k['ci_level']==.9875 for k in keys)==4
assert all(k['model']=='C-mean3' and k['layer']=='L16' and k['family']=='D' and k['stratum'] in ('H','J') and k['dose'] in (14,16) for k in keys if k['ci_level']==.9875)
print(json.dumps({'status':'pass','complete_keys':len(keys),'continuous_rows':2626,'classification_rows':4134,'mean3_mappings':'pass','condition_mappings':'pass','primary_intervals':4}))
