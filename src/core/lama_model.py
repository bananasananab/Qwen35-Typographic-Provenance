"""Official Big-LaMa generator with restricted checkpoint loading."""
import hashlib,sys
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from omegaconf import OmegaConf
from lama_safe import load_checkpoint_restricted


class BigLama:
 def __init__(self, base, source):
  sys.path.insert(0,str(Path(source).resolve()))
  from saicinpainting.training.modules.ffc import FFCResNetGenerator
  base=Path(base); checkpoint=base/'models/best.ckpt'
  with checkpoint.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
  if digest!='fccb7adffd53ec0974ee5503c3731c2c2f1e7e07856fd9228cdcc0b46fd5d423': raise ValueError('checkpoint mismatch')
  config=OmegaConf.load(base/'config.yaml'); kwargs=OmegaConf.to_container(config.generator,resolve=True)
  if kwargs.pop('kind')!='ffc_resnet': raise ValueError('unexpected generator')
  self.net=FFCResNetGenerator(**kwargs)
  state=load_checkpoint_restricted(checkpoint)['state_dict']
  weights={k.removeprefix('generator.'):v for k,v in state.items() if k.startswith('generator.')}
  self.net.load_state_dict(weights,strict=True); self.net.eval().to('cuda')
 def __call__(self,image,mask):
  x=torch.from_numpy(np.asarray(image).copy()).permute(2,0,1).unsqueeze(0).to('cuda',dtype=torch.float32)/255
  m=torch.from_numpy(np.asarray(mask).copy()).unsqueeze(0).unsqueeze(0).to('cuda',dtype=torch.float32)/255
  with torch.inference_mode():
   pred=self.net(torch.cat((x*(1-m),m),1)); output=pred*m+x*(1-m)
  if not torch.isfinite(output).all(): raise ValueError('nonfinite inpainting')
  result=(output[0].permute(1,2,0).clamp(0,1).mul(255).round().to(torch.uint8).cpu().numpy())
  return Image.fromarray(result)
