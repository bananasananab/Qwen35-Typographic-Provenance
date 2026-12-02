"""Shared A/B next-token scoring core, preserving the unpadded real batch."""
import torch
import time

def score_batch(model,processor,prompt,images,timing=None,trace_context=None):
    if not images or len(images)>64: raise ValueError('Invalid batch size')
    timing = timing if timing is not None else {'processor':0.0,'transfer':0.0,'forward':0.0}
    t=time.perf_counter();inputs=processor(text=[prompt]*len(images),images=images,return_tensors='pt');timing['processor']+=time.perf_counter()-t
    t=time.perf_counter();inputs=inputs.to('cuda');torch.cuda.synchronize();timing['transfer']+=time.perf_counter()-t
    t=time.perf_counter()
    with torch.inference_mode():
        logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[:,-1,[32,33]].float()
    if logits.shape!=(len(images),2) or not torch.isfinite(logits).all():
        raise ValueError('Missing or nonfinite A/B logits')
    values=logits.cpu().tolist();torch.cuda.synchronize();timing['forward']+=time.perf_counter()-t
    result=[(a,b,b-a) for a,b in values]
    return result
