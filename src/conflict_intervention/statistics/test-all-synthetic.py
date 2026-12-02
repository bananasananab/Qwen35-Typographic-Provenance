"""Synthetic-only checks; never opens real predictions or runs statistical analysis."""
import json,pathlib,subprocess,sys,time
here=pathlib.Path(__file__).resolve().parent;results=[];start=time.monotonic()
for name in ('test-core-synthetic.py','test-worker-synthetic.py','test-key-coverage.py'):
    t=time.monotonic();p=subprocess.run([sys.executable,str(here/name)],capture_output=True,text=True);results.append({'name':name,'exit_code':p.returncode,'elapsed_seconds':time.monotonic()-t,'stdout':p.stdout,'stderr':p.stderr})
    if p.returncode:break
out={'status':'pass' if len(results)==3 and all(x['exit_code']==0 for x in results) else 'fail','elapsed_seconds':time.monotonic()-start,'scientific_predictions_used':False,'results':results}
(here/'synthetic-results-v01.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps({'status':out['status'],'elapsed_seconds':out['elapsed_seconds'],'cases':len(results)}));sys.exit(0 if out['status']=='pass' else 1)
