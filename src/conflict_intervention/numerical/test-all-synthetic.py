"""Run artificial-only regression checks for numerical producer; never loads project features."""
import json,pathlib,subprocess,sys,time
here=pathlib.Path(__file__).resolve().parent
cases=[('kernel',[sys.executable,'-c','import test_kernel_synthetic as t;print(t.tests())']),('pair',[sys.executable,str(here/'test-pair-synthetic.py')]),('pair-unit',[sys.executable,str(here/'test-pair-unit-synthetic.py')]),('routing',[sys.executable,str(here/'test-routing-synthetic.py')]),('natural-input',[sys.executable,str(here/'test-natural-input-synthetic.py')]),('negative-gates',[sys.executable,str(here/'test-gates-synthetic.py')])]
# The copied legacy kernel test uses a hyphenated filename; load by public importlib.
cases[0]=('kernel',[sys.executable,'-c',"import importlib.util; s=importlib.util.spec_from_file_location('t','test-kernel-synthetic.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m);print(m.tests())"])
results=[];start=time.monotonic()
for name,cmd in cases:
    t=time.monotonic();p=subprocess.run(cmd,cwd=here,text=True,capture_output=True)
    results.append({'case':name,'exit_code':p.returncode,'elapsed_seconds':time.monotonic()-t,'stdout':p.stdout,'stderr':p.stderr})
    if p.returncode:break
out={'status':'pass' if len(results)==len(cases) and all(x['exit_code']==0 for x in results) else 'fail','elapsed_seconds':time.monotonic()-start,'scientific_data_used':False,'results':results}
(here/'synthetic-results-v01.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps({'status':out['status'],'elapsed_seconds':out['elapsed_seconds'],'cases':len(results)}));sys.exit(0 if out['status']=='pass' else 1)
