"""Single-forward L8/L16/final capture; no model or GPU is loaded at import."""
import torch

PATHS={'L8':'model.language_model.layers.7','L16':'model.language_model.layers.15','final':'model.language_model.norm'}

class Capture:
    def __init__(self,model,attention_mask,replacement_layer=None,replacement=None):
        self.model=model;self.mask=attention_mask;self.replacement_layer=replacement_layer;self.replacement=replacement
        self.handles=[];self.values={};self.original={};self.calls={name:0 for name in PATHS}
        positions=torch.arange(attention_mask.shape[1],device=attention_mask.device).expand_as(attention_mask)
        self.last=torch.where(attention_mask.bool(),positions,-1).max(dim=1).values
        if torch.any(self.last!=attention_mask.shape[1]-1):raise ValueError('effective token is not physical final position')
        if (replacement_layer is None)!=(replacement is None):raise ValueError('replacement layer and data must be paired')
        if replacement_layer not in (None,'L8','L16'):raise ValueError('invalid replacement layer')

    def _hook(self,name):
        def hook(module,args,output):
            self.calls[name]+=1
            if self.calls[name]!=1:raise ValueError('repeated hook: '+name)
            tensor=output[0] if isinstance(output,tuple) else output
            if not isinstance(tensor,torch.Tensor) or tensor.ndim!=3 or tensor.shape[:2]!=self.mask.shape or tensor.shape[2]!=2048 or tensor.dtype!=torch.bfloat16:
                raise ValueError('unexpected hook output: '+name)
            self.original[name]=tensor[:,-1,:].detach().clone()
            if name==self.replacement_layer:
                if self.replacement.dtype!=torch.bfloat16 or self.replacement.shape!=(tensor.shape[0],2048):raise ValueError('invalid replacement')
                modified=tensor.clone();modified[:,-1,:]=self.replacement.to(tensor.device)
                self.values[name]=modified[:,-1,:].detach().clone()
                if isinstance(output,tuple):return (modified,*output[1:])
                return modified
            self.values[name]=self.original[name]
        return hook

    def __enter__(self):
        try:
            for name,path in PATHS.items():self.handles.append(self.model.get_submodule(path).register_forward_hook(self._hook(name)))
        except Exception:
            self.__exit__(None,None,None);raise
        return self

    def __exit__(self,*args):
        for handle in self.handles:handle.remove()
        self.handles.clear()

    def results(self):
        if any(n!=1 for n in self.calls.values()):raise ValueError('missing or repeated hook')
        return torch.stack([self.values[n] for n in ('L8','L16','final')],dim=1)


def forward(model,inputs,replacement_layer=None,replacement=None):
    if model.training:raise ValueError('model must be in eval mode')
    if any(x in inputs for x in ('past_key_values','use_cache','logits_to_keep')):raise ValueError('cache controls reserved')
    with Capture(model,inputs['attention_mask'],replacement_layer,replacement) as capture:
        with torch.inference_mode():
            output=model(**inputs,use_cache=False,past_key_values=None,logits_to_keep=1)
            logits=output.logits[:,-1,[32,33]].float();states=capture.results()
    evidence={'last_positions':capture.last.detach().cpu().tolist(),'physical_last_position':inputs['attention_mask'].shape[1]-1,'hook_calls':dict(capture.calls),'replacement_layer':replacement_layer}
    prewrite = None if replacement_layer is None else capture.original[replacement_layer]
    return logits,states,prewrite,evidence


def bits(tensor):
    if tensor.dtype!=torch.bfloat16:raise ValueError('expected BF16 tensor')
    return tensor.detach().contiguous().cpu().view(torch.uint16).numpy()
