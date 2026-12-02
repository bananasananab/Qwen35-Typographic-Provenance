"""Register separate erase environment; preserve actual interpreter/dependency failure."""
import argparse,hashlib,json,subprocess
from pathlib import Path

def main():
 p=argparse.ArgumentParser();p.add_argument('--python',required=True);p.add_argument('--config',required=True);p.add_argument('--fingerprint',required=True);p.add_argument('--out',required=True);a=p.parse_args()
 try:
  r=subprocess.run([a.python,str(Path(__file__).with_name('erase_guard.py')),'register','--config',a.config,'--out',a.fingerprint],text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 except FileNotFoundError as exc:
  obj={'status':'unavailable','reason':'venv_unavailable','detail':str(exc)}
 else:
  if r.returncode==0:obj={'status':'available','fingerprint':a.fingerprint,'fingerprint_sha256':hashlib.sha256(Path(a.fingerprint).read_bytes()).hexdigest(),'stdout':r.stdout,'stderr':r.stderr}
  elif 'PackageNotFoundError' in r.stderr or 'No module named' in r.stderr:obj={'status':'unavailable','reason':'venv_unavailable','stdout':r.stdout,'stderr':r.stderr,'exit_code':r.returncode}
  else:raise RuntimeError('Erase setup failed, not an availability exception: '+r.stderr)
 with open(a.out,'x',encoding='utf8') as f:json.dump(obj,f,indent=2)
if __name__=='__main__':main()
