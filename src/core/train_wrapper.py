"""Preserve the frozen trainer while recording process GPU memory diagnostics."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import time

p=argparse.ArgumentParser(); p.add_argument('--memory-out',required=True); a,rest=p.parse_known_args()
if Path(a.memory_out).exists(): raise FileExistsError(a.memory_out)
import torch
torch.cuda.reset_peak_memory_stats(); start=time.monotonic(); status='failed'
try:
    sys.argv=[str(Path(__file__).with_name('train.py')),*rest]
    runpy.run_path(sys.argv[0],run_name='__main__'); status='ok'
finally:
    with open(a.memory_out,'x',encoding='utf8') as f:
        json.dump({'status':status,'seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved()},f,indent=2)
