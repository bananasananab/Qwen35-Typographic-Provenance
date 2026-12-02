"""Artificial preflight stops before pair allocation on invalid Q or insufficient storage."""
import hashlib,json,pathlib,tempfile
import driver

with tempfile.TemporaryDirectory(dir=pathlib.Path(__file__).parent) as tmp:
    root=pathlib.Path(tmp);base=root/'base';base.mkdir();natural=root/'natural-lock.json';natural.write_text('{}')
    counts={'Q_pass':96000,'Q_other':0,'random_pass':95999,'random_fail':1,'random_other':0,'control_pass':48000,'control_other':0}
    def write_lock(status,counts):
        p=base/'base128-lock.json';p.write_text(json.dumps({'status':status,'natural_lock_sha256':driver.sha(natural),'counts':counts,'files':{}}));return driver.sha(p)
    oldnat,oldcounts,oldstat=driver.natural_and_public,driver.count_rows,getattr(driver.os,'statvfs',None)
    driver.natural_and_public=lambda r:(root,natural,root/'natural.npy',[],[],[])
    driver.count_rows=lambda b:counts
    class Stat:f_bavail=1000000000;f_frsize=4096
    driver.os.statvfs=lambda p:Stat()
    try:
        r={'base_directory':str(base),'base_lock_sha256':write_lock('eligible_for_pair',counts),'output_directory':str(root/'pair-out'),'local_available_bytes':0,'local_floor_bytes':0,'prior_combined_bytes':16000000000}
        try:driver.finalpair(r,'fake-release');raise AssertionError('insufficient storage accepted')
        except ValueError as exc:assert 'storage preflight' in str(exc)
        assert not pathlib.Path(r['output_directory']).exists()
        r['base_lock_sha256']=write_lock('numerical_failure',counts)
        try:driver.finalpair(r,'fake-release');raise AssertionError('Q or invalid failure accepted')
        except ValueError as exc:assert 'base not eligible' in str(exc)
        assert not pathlib.Path(r['output_directory']).exists()
    finally:
        driver.natural_and_public,driver.count_rows=oldnat,oldcounts
        if oldstat is None:del driver.os.statvfs
        else:driver.os.statvfs=oldstat
    print(json.dumps({'status':'pass','insufficient_storage_stops_before_pair':'pass','invalid_base_stops':'pass'}))
