"""P seed-one scoring, with each full dialogue generated afresh."""
from aux_common import score_items

def run(items,model,processor,split,out,threshold=None):
    from pipeline_p import score_p
    return score_items(items,lambda images:[score_p(model,processor,images[0])],'P',20261111,split,out,threshold=threshold,batch=1)
