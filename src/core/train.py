"""Train one protocol arm; partial checkpoints are not formal models."""
import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from model import load_detector, attach_lora
from manifests import load_manifest, verify_images
from render_views import train_view
from schedule import make_schedule


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--arm', choices=['C', 'T', 'N'], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--steps', type=int, choices=[1250], default=1250)
    parser.add_argument('--model', required=True)
    parser.add_argument('--data-root', required=True, help='Root directory of reconstructed 448x448 images (e.g. data from scripts/prepare_datasets.py --out-dir data)')
    parser.add_argument('--manifest', type=Path, help='Optional training manifest (.jsonl or .jsonl.gz); defaults to results/manifests/t1_train.jsonl.gz')
    parser.add_argument('--fonts', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after', type=int)
    args = parser.parse_args()
    if not 1 <= args.steps <= 1250: raise ValueError('Invalid number of steps')
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        raise ValueError('Invalid stop-after')
    import os
    os.environ['TYPO_DATA_ROOT'] = args.data_root
    from render_views import configure_fonts
    configure_fonts(args.fonts)
    args.out.mkdir(parents=True, exist_ok=True)
    if (args.out / 'weights.pt').exists(): raise FileExistsError('Run already complete')
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    from preflight import verify_model
    verify_model(args.model)
    model, processor, prompt = load_detector(args.model)
    modules = attach_lora(model)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4, betas=(.9,.999), eps=1e-8, weight_decay=0)
    rows = load_manifest('train', manifest_path=args.manifest); verify_images(rows)
    if len(rows) != 10000: raise ValueError('Train manifest must contain 10000 rows')
    order, selected = make_schedule(rows, args.seed)
    checkpoint = args.out / 'checkpoint.pt'
    start_step = 0
    if args.resume:
        sidecar = args.out / 'checkpoint.sha256'
        expected = sidecar.read_text(encoding='ascii').strip()
        with checkpoint.open('rb') as f: actual = hashlib.file_digest(f, 'sha256').hexdigest()
        if actual != expected: raise ValueError('Checkpoint hash mismatch')
        saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (saved['arm'], saved['seed'], saved['steps']) != (args.arm, args.seed, args.steps):
            raise ValueError('Checkpoint configuration mismatch')
        parameters = dict(model.named_parameters())
        for name, value in saved['state'].items(): parameters[name].data.copy_(value.to(parameters[name].device))
        optimizer.load_state_dict(saved['optimizer'])
        torch.set_rng_state(saved['cpu_rng']); torch.cuda.set_rng_state(saved['cuda_rng'])
        start_step = saved['step']
    elif checkpoint.exists():
        raise FileExistsError('Existing checkpoint; use --resume')
    start = time.perf_counter()
    log_path = args.out / ('train-log-resume-' + str(start_step) + '.jsonl' if args.resume else 'train-log.jsonl')
    with log_path.open('x', encoding='utf8') as log:
        for step in range(start_step, args.stop_after or args.steps):
            ids = order[step*8:(step+1)*8]
            images = []
            batch_schedule = []
            for i in ids:
                with Image.open(rows[i]['image_path']) as im:
                    image = im.convert('RGB')
                image, geometry = train_view(image, rows[i], i, args.seed, selected, args.arm)
                batch_schedule.append({'index':i, 'id':rows[i]['id'], 'label':rows[i]['label'],
                                       'selection':selected.get(i), 'geometry':geometry})
                images.append(image)
            inputs = processor(text=[prompt]*len(ids), images=images, return_tensors='pt').to('cuda')
            labels = torch.tensor([rows[i]['label'] for i in ids], device='cuda')
            warmup = math.ceil(args.steps * .03)
            scale = (step + 1) / warmup if step < warmup else .5 * (1 + math.cos(math.pi * (step-warmup)/(args.steps-warmup))) if args.steps > warmup else 1
            for group in optimizer.param_groups: group['lr'] = 1e-4 * scale
            optimizer.zero_grad(set_to_none=True)
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1, [32,33]].float()
            loss = torch.nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss')
            loss.backward()
            grad = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            if not math.isfinite(grad) or grad == 0: raise RuntimeError('Bad LoRA gradient')
            optimizer.step()
            record = {'step': step+1, 'loss': loss.item(), 'grad_norm': grad, 'seconds': time.perf_counter()-start,
                      'schedule':batch_schedule}
            log.write(json.dumps(record)+'\n'); log.flush()
            print(json.dumps(record), flush=True)
            if (step + 1) % 25 == 0 and step + 1 < args.steps:
                state = {n: p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
                temp = args.out / 'checkpoint.tmp'
                torch.save({'arm':args.arm,'seed':args.seed,'steps':args.steps,'step':step+1,'state':state,
                            'optimizer':optimizer.state_dict(),'cpu_rng':torch.get_rng_state(),
                            'cuda_rng':torch.cuda.get_rng_state()}, temp)
                temp.replace(checkpoint)
                with checkpoint.open('rb') as f: digest = hashlib.file_digest(f, 'sha256').hexdigest()
                (args.out / 'checkpoint.sha256').write_text(digest,encoding='ascii')
    state = {n: p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
    if args.stop_after is not None and args.stop_after < args.steps:
        torch.save({'arm': args.arm, 'seed': args.seed, 'steps': args.stop_after, 'modules': modules, 'state': state}, args.out / 'partial-weights.pt')
        return
    torch.save({'arm': args.arm, 'seed': args.seed, 'steps': args.steps, 'modules': modules, 'state': state}, args.out / 'weights.pt')

if __name__ == '__main__': main()
