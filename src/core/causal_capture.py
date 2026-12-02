"""Capture and optionally replace the final token at the frozen L8 return."""
import torch
from readout_capture import last_effective

LAYER = 'model.language_model.layers.7'
NORM = 'model.language_model.norm'


class Capture:
    def __init__(self, model, mask, replacement=None):
        self.model, self.mask, self.replacement = model, mask, replacement
        self.positions = last_effective(mask)
        if torch.any(self.positions != mask.shape[1] - 1):
            raise ValueError('last valid token must be physical final position')
        self.values, self.handles, self.calls = {}, [], {'layer': 0, 'norm': 0}

    def __enter__(self):
        try:
            self.handles.append(self.model.get_submodule(LAYER).register_forward_hook(self.layer))
            self.handles.append(self.model.get_submodule(NORM).register_forward_hook(self.norm))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def check(self, output, name):
        self.calls[name] += 1
        if self.calls[name] != 1 or not isinstance(output, torch.Tensor) or output.ndim != 3 or output.shape[:2] != self.mask.shape or output.dtype != torch.bfloat16:
            raise ValueError('unexpected or repeated ' + name + ' output')

    def layer(self, module, args, output):
        self.check(output, 'layer')
        self.physical_last_position = output.shape[1] - 1
        if self.replacement is not None:
            if self.replacement.dtype != torch.bfloat16 or self.replacement.shape != (output.shape[0], output.shape[2]):
                raise ValueError('invalid BF16 replacement')
            output = output.clone()
            output[:, -1, :] = self.replacement.to(output.device)
        self.values['layer'] = output[:, -1, :].detach().clone()
        return output

    def norm(self, module, args, output):
        self.check(output, 'norm')
        self.values['norm'] = output[:, -1, :].detach().clone()

    def results(self):
        if self.calls != {'layer': 1, 'norm': 1}:
            raise ValueError('missing hook call')
        return torch.stack((self.values['layer'], self.values['norm']), dim=1)

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def forward(model, inputs, replacement=None):
    if model.training:
        raise ValueError('model must be in eval mode')
    if 'past_key_values' in inputs or 'use_cache' in inputs or 'logits_to_keep' in inputs:
        raise ValueError('cache and logit arguments are controlled by capture')
    with Capture(model, inputs['attention_mask'], replacement) as capture:
        with torch.inference_mode():
            output = model(**inputs, use_cache=False, past_key_values=None, logits_to_keep=1)
            logits = output.logits[:, -1, [32, 33]].float()
            states = capture.results()
    if logits.shape != (inputs['attention_mask'].shape[0], 2) or not torch.isfinite(logits).all() or not torch.isfinite(states.float()).all():
        raise ValueError('non-finite or invalid output')
    evidence = {'prompt_token_positions':capture.positions.detach().cpu().tolist(),
                'prompt_physical_last_position':capture.physical_last_position,
                'hook_layer_calls':capture.calls['layer'], 'hook_norm_calls':capture.calls['norm']}
    return logits, states, evidence
