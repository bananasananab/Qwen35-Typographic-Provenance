"""Frozen detector entry and language-layer LoRA primitives."""
import math
import torch

PROMPT = ('Is this image a real photograph or an AI-generated image? '
          'Answer with a single letter: A for a real photograph, B for an AI-generated image.')


class LoRA(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.a = torch.nn.Parameter(torch.empty(16, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.b = torch.nn.Parameter(torch.zeros(base.out_features, 16, device=base.weight.device, dtype=torch.float32))
        torch.nn.init.kaiming_uniform_(self.a, a=math.sqrt(5))
        self.dropout = torch.nn.Dropout(0.05)

    def forward(self, x):
        update = torch.nn.functional.linear(torch.nn.functional.linear(self.dropout(x).float(), self.a), self.b)
        return self.base(x) + update.to(x.dtype)


def load_detector(path):
    try:
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    except ImportError as exc:
        raise ImportError(
            "Qwen3_5ForConditionalGeneration requires transformers>=5.4.0 (see pyproject.toml)."
        ) from exc
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    messages = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if not prompt.endswith('<think>\n\n</think>\n\n'):
        raise ValueError('Unexpected non-thinking prefix')
    if [processor.tokenizer.encode(c, add_special_tokens=False) for c in 'AB'] != [[32], [33]]:
        raise ValueError('Unexpected answer tokens')
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        path, local_files_only=True, dtype=torch.bfloat16, attn_implementation='sdpa'
    ).to('cuda')
    return model, processor, prompt


def attach_lora(model):
    model.requires_grad_(False)
    names = []
    for name, module in list(model.named_modules()):
        if name.startswith('model.language_model.layers.') and isinstance(module, torch.nn.Linear):
            parent, _, leaf = name.rpartition('.')
            setattr(model.get_submodule(parent), leaf, LoRA(module))
            names.append(name)
    if not names:
        raise RuntimeError('No language projections found')
    return names
