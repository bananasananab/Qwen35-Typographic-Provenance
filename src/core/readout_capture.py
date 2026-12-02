"""Read-only hooks for the frozen Qwen3.5 answer-position experiment.

Paths and ordering correspond to transformers 5.4.0 Qwen3_5ForConditionalGeneration.
The caller owns model loading, input processing, evidence binding and completion manifest.
"""
import json
from pathlib import Path
import numpy as np
import torch

LANGUAGE_PATHS = ('model.language_model.layers.7', 'model.language_model.layers.15', 'model.language_model.norm')
PROJECTOR_PATH = 'model.visual.merger'


def last_effective(mask):
    if mask.ndim != 2 or not torch.all((mask == 0) | (mask == 1)):
        raise ValueError('invalid attention mask')
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    last = positions.masked_fill(mask == 0, -1).max(dim=1).values
    if torch.any(last < 0): raise ValueError('empty prompt')
    return last


def pool_projector(output, grid, batch):
    # image_grid_thw is pre-merge; 448/16=28, merge=2 -> 14x14.
    if grid.shape != (batch, 3) or not torch.all(grid == torch.tensor([1,28,28], device=grid.device)):
        raise ValueError('expected one 28x28 patch grid per image')
    if output.ndim != 2 or output.shape[0] != batch * 196 or output.dtype != torch.bfloat16:
        raise ValueError('unexpected projector output')
    x = output.reshape(batch,196,-1)
    return torch.stack((x.mean(dim=1), x[:,:14].mean(dim=1), x[:,14:].mean(dim=1)), dim=1)


class Capture:
    def __init__(self, model, attention_mask, image_grid_thw):
        self.model = model
        self.mask = attention_mask
        self.grid = image_grid_thw
        self.positions = last_effective(attention_mask)
        # Original logits_to_keep=1 always scores the physical final position.
        if torch.any(self.positions != attention_mask.shape[1] - 1):
            raise ValueError('original final logit does not predict from last effective prompt token')
        self.values = {}
        self.handles = []

    def __enter__(self):
        try:
            for i, path in enumerate(LANGUAGE_PATHS):
                self.handles.append(self.model.get_submodule(path).register_forward_hook(self._language(i)))
            self.handles.append(self.model.get_submodule(PROJECTOR_PATH).register_forward_hook(self._projector))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def _language(self, index):
        def hook(module, args, output):
            if index in self.values: raise ValueError('language hook called twice')
            x = output[0] if isinstance(output, tuple) else output
            if x.ndim != 3 or x.shape[:2] != self.mask.shape or x.dtype != torch.bfloat16:
                raise ValueError('unexpected language output')
            pos = self.positions.to(x.device)
            self.values[index] = x[torch.arange(x.shape[0], device=x.device), pos].detach()
        return hook

    def _projector(self, module, args, output):
        if 'projector' in self.values: raise ValueError('projector hook called twice')
        self.values['projector'] = pool_projector(output, self.grid, self.mask.shape[0]).detach()

    def results(self):
        if set(self.values) != {0,1,2,'projector'}: raise ValueError('missing capture')
        return torch.stack([self.values[i] for i in range(3)], dim=1), self.values['projector']

    def __exit__(self, *args):
        for h in self.handles: h.remove()
        self.handles.clear()


def capture_forward(model, inputs):
    if model.training: raise ValueError('model must be in eval mode')
    with Capture(model, inputs['attention_mask'], inputs['image_grid_thw']) as capture:
        with torch.inference_mode():
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:,-1,[32,33]].float()
            language, projector = capture.results()
    if logits.shape != (inputs['attention_mask'].shape[0],2) or not torch.isfinite(logits).all():
        raise ValueError('invalid original A/B logits')
    scores = [(a,b,b-a) for a,b in logits.cpu().tolist()]
    return scores, language, projector


class BF16Writer:
    """Single new, sequential, preallocated raw-BF16 NPY. Partial marker is not a completion manifest."""
    def __init__(self, path, shape):
        self.path = Path(path)
        self.marker = self.path.with_name(self.path.name + '.partial')
        if len(shape) != 3 or shape[1] != 3 or min(shape) <= 0: raise ValueError('invalid array shape')
        if self.path.exists() or self.marker.exists(): raise FileExistsError(str(self.path))
        with self.marker.open('x', encoding='utf8') as f: json.dump({'shape': list(shape), 'status':'partial'}, f)
        with self.path.open('xb'): pass
        self.array = np.lib.format.open_memmap(self.path, mode='w+', dtype='<u2', shape=tuple(shape))
        self.next = 0

    def append(self, batch):
        if batch.dtype != torch.bfloat16 or batch.ndim != 3 or tuple(batch.shape[1:]) != tuple(self.array.shape[1:]):
            raise ValueError('expected raw bfloat16 batch with matching shape')
        end = self.next + len(batch)
        if len(batch) == 0 or end > len(self.array): raise ValueError('invalid batch length')
        bits = batch.detach().cpu().contiguous().view(torch.uint16).numpy()
        self.array[self.next:end] = bits
        self.array.flush()
        self.next = end

    def finish(self):
        if self.next != len(self.array): raise ValueError('incomplete array')
        self.array.flush()
        del self.array
        self.marker.unlink()
