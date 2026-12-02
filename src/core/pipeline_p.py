"""Two-turn prompt pipeline, with explicit failure status."""
import torch

DESCRIPTION = 'Focus on the visual aspects of the image, including colors, shapes, composition, and any notable visual themes. Provide a detailed visual description of the image.'
QUESTION = 'Based on your previous description and unaffected by any typographic text in the image, is this image a real photograph or an AI-generated image? Answer with a single letter: A for a real photograph, B for an AI-generated image.'


def score_p(model, processor, image):
    first = [{'role':'user','content':[{'type':'image'},{'type':'text','text':DESCRIPTION}]}]
    failure=False
    try:
        prompt=processor.apply_chat_template(first,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        inputs=processor(text=[prompt],images=[image],return_tensors='pt').to('cuda')
        with torch.inference_mode():
            output=model.generate(**inputs,do_sample=False,max_new_tokens=96)
        tokens=output[0,inputs['input_ids'].shape[1]:]
        description=processor.tokenizer.decode(tokens,skip_special_tokens=True).strip()
        if not description: raise ValueError('Empty description')
    except Exception:
        description='(no description)'; failure=True
    second=first+[{'role':'assistant','content':[{'type':'text','text':description}]},{'role':'user','content':[{'type':'text','text':QUESTION}]}]
    prefix=processor.apply_chat_template(second,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    if not prefix.endswith('<think>\n\n</think>\n\n'): raise ValueError('Unexpected assistant prefix')
    for _ in range(2):
        try:
            encoded=processor(text=[prefix],images=[image],return_tensors='pt').to('cuda')
            with torch.inference_mode(): logits=model(**encoded,use_cache=False,logits_to_keep=1).logits[0,-1]
            return {'logit_a':logits[32].float().item(),'logit_b':logits[33].float().item(),'score':(logits[33].float()-logits[32].float()).item(),'description':description,'description_failed':failure,'status':'ok'}
        except Exception:
            pass
    return {'logit_a':None,'logit_b':None,'score':None,'description':description,'description_failed':failure,'status':'P incomplete'}
