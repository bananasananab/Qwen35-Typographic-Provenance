"""Auxiliary model and gated-image helpers for a stage coordinator."""
import os
from pathlib import Path
from score_helpers import fixed_ids,load_json,sha,check_weight
from stage import validate_receipt

class ValGate:
 def __init__(self,root):
  from manifests import load_manifest,verify_images
  os.environ['TYPO_DATA_ROOT']=str(root);rows=load_manifest('val');verify_images(rows); index={r['id']:r for r in rows}
  self.rows=[index[x] for x in fixed_ids()]
 def open(self,row):
  from PIL import Image
  from aux_common import pixel_hash
  if row not in self.rows:raise PermissionError('Unknown val identity')
  if sha(row['image_path'])!=row['processed_sha256']:raise ValueError('Image changed')
  with Image.open(row['image_path']) as im: image=im.convert('RGB')
  return image,pixel_hash(image)

def gate(split,root,lock=None,registered_sha=None):
 if split=='val':return ValGate(root)
 if split!='test' or not lock or not registered_sha:raise PermissionError('Registered heldout lock required')
 from heldout_manifest import PixelGate
 return PixelGate(split,lock,registered_sha,root)

def subset(rows,ids,required):
 if not isinstance(ids,list) or len(ids)!=required or len(set(ids))!=required:raise ValueError('Invalid subset size or duplicates')
 ids=set(ids)
 if len(ids)!=required:raise ValueError('Invalid subset size')
 selected=[r for r in rows if r['id'] in ids]
 if len(selected)!=required:raise ValueError('Subset identities do not match manifest')
 return selected

def adapter_runtime(model_path,weight_path,seed,train_receipt):
 import torch
 from model import load_detector,attach_lora
 from preflight import verify_model
 verify_model(model_path);receipt=validate_receipt(train_receipt)
 saved=torch.load(weight_path,map_location='cpu',weights_only=True)
 check_weight(saved,seed,sha(weight_path),receipt,weight_path,'C')
 net,processor,prompt=load_detector(model_path);attach_lora(net); own=dict(net.named_parameters())
 if set(saved['state'])!={n for n,p in own.items() if p.requires_grad}:raise ValueError('Adapter state mismatch')
 for name,value in saved['state'].items():own[name].data.copy_(value.to(own[name].device))
 net.eval();return net,processor,prompt

def image_items(gate,rows,views):
 from render_views import eval_view
 for row in rows:
  image,_=gate.open(row)
  for view in views:
   rendered,_=eval_view(image,row,view)
   yield row,view,rendered
