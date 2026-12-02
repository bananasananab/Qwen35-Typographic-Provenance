import argparse, datetime, hashlib, json, platform, subprocess, sys, time
from pathlib import Path
from manifests import file_hash, resolve_manifest_path
P=Path(__file__).resolve().parent

def stable_hash(stable):
    return hashlib.sha256(json.dumps(stable,sort_keys=True,separators=(',',':')).encode()).hexdigest()

def check(saved, current):
    for obj in (saved,current):
        if obj['stable_sha256']!=stable_hash(obj['stable']): raise ValueError('fingerprint hash invalid')
    if saved['stable']!=current['stable']: raise ValueError('stable fingerprint mismatch')

def collect(model, fonts):
    import torch, torchvision, transformers, numpy, PIL
    start=time.monotonic()
    freeze=subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).replace('\r\n','\n')
    try: gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip()
    except (OSError,subprocess.CalledProcessError): gpu=None
    model_names=json.loads((P/'model-hashes.json').read_text(encoding='utf8'))
    font_names=('DejaVuSans.ttf','arial.ttf','consolab.ttf','msyh.ttc')
    stable={'python':platform.python_version(),'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda_build':torch.version.cuda,'gpu_driver':gpu,'gpu_capability':[list(torch.cuda.get_device_capability(i)) for i in range(torch.cuda.device_count())], 'transformers':transformers.__version__,'numpy':numpy.__version__,'pillow':PIL.__version__,'pip_freeze_sha256':hashlib.sha256(freeze.encode()).hexdigest(),'matmul_allow_tf32':torch.backends.cuda.matmul.allow_tf32,'cudnn_allow_tf32':torch.backends.cudnn.allow_tf32,'cudnn_benchmark':torch.backends.cudnn.benchmark,'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'sdpa':{name:getattr(torch.backends.cuda,name)() for name in ('flash_sdp_enabled','mem_efficient_sdp_enabled','math_sdp_enabled','cudnn_sdp_enabled','is_flash_attention_available')},'package_manifest_sha256':file_hash(P/'package-manifest.json'),'model_files':{n:file_hash(Path(model)/n) for n in model_names},'fonts':{n:file_hash(Path(fonts)/n) for n in font_names},'manifests':{n:file_hash(resolve_manifest_path(n)) for n in ('train','val')}}
    return {'stable':stable,'stable_sha256':stable_hash(stable),'observed':{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-start}}

def main():
    a=argparse.ArgumentParser(); a.add_argument('--model',required=True); a.add_argument('--fonts',required=True); a.add_argument('--out',required=True); a.add_argument('--check'); x=a.parse_args()
    obj=collect(x.model,x.fonts)
    if x.check: check(json.loads(Path(x.check).read_text(encoding='utf8')),obj)
    with open(x.out,'x',encoding='utf8') as f: json.dump(obj,f,indent=2)
if __name__=='__main__': main()
