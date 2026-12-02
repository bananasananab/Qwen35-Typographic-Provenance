"""Fixed full main schedule; no data-dependent model, identity or condition selection."""
import bridge_core as core
CONDITIONS=({'kind':'self','dose':None,'sign':None},{'kind':'F','dose':None,'sign':None},*({'kind':kind,'dose':dose,'sign':sign} for dose in (14,16) for kind in ('Q','random') for sign in (-1,1)))
def jobs():
 for mi,model in enumerate(core.MODELS):
  for ci,condition in enumerate(CONDITIONS):
   for ri,recipient in enumerate(('REAL','FAKE')):
    for bi in range(150):
     for li,layer in enumerate(('L8','L16')):
      yield mi,model,ci,condition,ri,recipient,bi,li,layer
