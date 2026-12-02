"""Independent original-model A0 scorer; never loads a C adapter."""
from aux_common import score_items

def load_original(model_path):
    from preflight import verify_model
    from model import load_detector
    verify_model(model_path)
    model,processor,prompt=load_detector(model_path)
    model.eval()
    return model,processor,prompt

def run(items,runtime,split,out,threshold=None):
    from score_core import score_batch
    return score_items(items,lambda images:score_batch(*runtime,images),'A0',0,split,out,threshold=threshold,batch=16)
