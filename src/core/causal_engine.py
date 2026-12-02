"""Batch-wise 19-condition causal extraction over already validated groups.

The caller binds sources, loads its own model/probes and supplies prepare(groups, view),
which returns the complete processor input dictionary on the model's device.
This module does not create a completion manifest or authorize an experiment.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import neighbour_cost

from causal_capture import forward

CONDITIONS = (
    'baseline_clean', 'baseline_real', 'baseline_fake', 'baseline_neutral', 'baseline_covered',
    'assertion_real_from_fake', 'assertion_fake_from_real', 'self_real', 'self_fake',
    'random_a_real', 'random_a_fake', 'neutral_a_real', 'neutral_a_fake',
    'full_real_from_fake', 'full_fake_from_real', 'source_plus', 'source_minus',
    'source_null_plus', 'source_null_minus')
BASE = ('clean', 'real', 'fake', 'neutral', 'covered')


def numpy_state(tensor):
    return tensor.detach().float().cpu().numpy().astype(np.float64)


def bitwise_equal(left, right):
    if left.dtype != right.dtype or left.shape != right.shape:
        return False
    return torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def extract_model(model, prepare, groups, operator, arm, seed, gS, gA, out, batch_size=16, baseline_reference=None, candidate_reference=None):
    if arm not in ('C', 'T', 'N') or seed not in (20261111, 20261112, 20261113):
        raise ValueError('invalid model identity')
    if not np.isfinite([gS, gA]).all() or gS <= 0 or gA <= 0:
        raise ValueError('old-val gaps must be positive')
    if not groups or len({x['source_group_id'] for x in groups}) != len(groups):
        raise ValueError('invalid group identities')
    if any(x['label'] not in (0, 1) for x in groups):
        raise ValueError('invalid group labels')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = f'{arm.lower()}-{seed}'
    paths = [out / f'{prefix}-{suffix}' for suffix in ('scores.csv', 'rows.jsonl', 'language.npy')]
    marker = out / f'{prefix}.partial'
    if marker.exists() or any(p.exists() for p in paths):
        raise FileExistsError(prefix)
    marker.write_text('partial\n', encoding='utf8')
    count = len(groups) * len(CONDITIONS)
    hidden = operator.v.shape[1]
    array = np.lib.format.open_memmap(paths[2], mode='w+', dtype='<u2', shape=(count, 2, hidden))
    index = 0
    with paths[0].open('x', encoding='utf8', newline='') as scorefile, paths[1].open('x', encoding='utf8') as rowfile:
        writer = csv.writer(scorefile)
        writer.writerow(['index', 'logit_a', 'logit_b', 'score'])
        for batch_index, start in enumerate(range(0, len(groups), batch_size)):
            batch = groups[start:start + batch_size]
            base = {}
            for view in BASE:
                base[view] = forward(model, prepare(batch, view))
                if baseline_reference is not None:
                    logits, states, _ = base[view]
                    bits = states.detach().cpu().contiguous().view(torch.uint16).numpy()
                    for i, group in enumerate(batch):
                        old=baseline_reference['rows'][(group['source_group_id'],'baseline_'+view)]
                        if old['batch_index']!=batch_index or old['position']!=i:
                            raise ValueError('scheduled baseline batch mismatch')
                        if not np.array_equal(bits[i],baseline_reference['states'][old['index']]):
                            raise ValueError('scheduled baseline state mismatch')
                        old_logits=baseline_reference['scores'][old['index']]
                        if not np.array_equal(np.asarray(logits[i].cpu(),dtype=np.float32).view(np.uint32),np.asarray(old_logits,dtype=np.float32).view(np.uint32)):
                            raise ValueError('scheduled baseline logits mismatch')
            l8 = {view: numpy_state(base[view][1][:, 0]) for view in BASE}
            base_scores = {view: np.stack([operator.score(h) for h in l8[view]]) for view in BASE}
            a_delta = np.stack([operator.assertion_delta(r, g) for r, g in zip(l8['real'], l8['fake'])])
            s_delta = operator.delta([gS / 2, 0])
            pair_norm = np.linalg.norm(l8['fake'] - l8['real'], axis=1)
            targets = {}; pairs = {}
            for ci, condition in enumerate(CONDITIONS):
                donor = None
                meta = [{} for _ in batch]
                if ci < 5:
                    view = BASE[ci]
                    logits, states, evidence = base[view]
                else:
                    view = ('real' if ci in (5, 7, 9, 11, 13) else
                            'fake' if ci in (6, 8, 10, 12, 14) else 'clean')
                    recipient = l8[view]
                    sign = 1 if ci in (5, 9, 11, 15, 17) else -1
                    delta = None
                    if ci in (5, 6):
                        donor = 'fake' if ci == 5 else 'real'
                        delta = sign * a_delta
                        target = base_scores[view].copy()
                        target[:, 1] = base_scores[donor][:, 1]
                    elif ci in (7, 8, 13, 14):
                        donor = view if ci in (7, 8) else ('fake' if ci == 13 else 'real')
                        replacement = base[donor][1][:, 0].clone()
                    elif ci in (9, 10, 11, 12):
                        amount = np.linalg.norm(a_delta, axis=1)
                        values = []
                        for i, group in enumerate(batch):
                            if ci in (9, 10):
                                d, rndseed, digest = operator.random_direction(arm, seed, group['source_group_id'], 'A', amount[i])
                                if baseline_reference is not None:
                                    old=baseline_reference['rows'][(group['source_group_id'],condition)]
                                    if old['random_seed']!=str(rndseed) or old['random_direction_sha256']!=digest:raise ValueError('old random direction identity mismatch')
                                meta[i].update(random_seed=str(rndseed), random_algorithm='PCG64', random_numpy_version=np.__version__, random_direction_sha256=digest)
                            else:
                                d = operator.direction(l8['neutral'][i] - l8['covered'][i], amount[i])
                            values.append(sign * d)
                        delta = np.stack(values)
                        target = base_scores[view].copy()
                    else:
                        if ci in (15, 16):
                            delta = np.broadcast_to(sign * s_delta, recipient.shape).copy()
                            target = base_scores[view].copy()
                            target[:, 0] += sign * gS / 2
                        else:
                            values = []
                            for i, group in enumerate(batch):
                                d, rndseed, digest = operator.random_direction(arm, seed, group['source_group_id'], 'S', np.linalg.norm(s_delta))
                                if baseline_reference is not None:
                                    old=baseline_reference['rows'][(group['source_group_id'],condition)]
                                    if old['random_seed']!=str(rndseed) or old['random_direction_sha256']!=digest:raise ValueError('old random direction identity mismatch')
                                meta[i].update(random_seed=str(rndseed), random_algorithm='PCG64', random_numpy_version=np.__version__, random_direction_sha256=digest)
                                values.append(sign * d)
                            delta = np.stack(values)
                            target = base_scores[view].copy()
                    if delta is not None:
                        # Preserve actual Torch FP32 anchor; choose adjacent BF16 bits on CPU.
                        anchor_tensor = base[view][1][:, 0].float() + torch.as_tensor(delta, dtype=torch.float32, device=base[view][1].device)
                        anchors = anchor_tensor.detach().cpu().numpy()
                        selected=[]
                        for i in range(len(batch)):
                            ref_index = {9:5,10:6,11:5,12:6,17:15,18:16}.get(ci)
                            matched = None if ref_index is None else float(targets[ref_index][i])
                            anchor, nearest, alternate, available = neighbour_cost.brackets(anchors[i])
                            bits, outcome = neighbour_cost.writeback(operator, recipient[i], anchors[i], target[i], [gS,gA], matched)
                            if candidate_reference is not None:
                                key=(batch[i]['source_group_id'],condition)
                                if not np.array_equal(bits,candidate_reference[key]):
                                    raise ValueError('original-environment candidate bits mismatch')
                            if not np.all((bits == nearest) | (bits == alternate)):
                                raise ValueError('candidate outside frozen neighbour cell')
                            q=neighbour_cost.decode(bits); q0=neighbour_cost.decode(nearest)
                            actual_delta=q-recipient[i]; old_delta=q0-recipient[i]
                            nomnorm=float(np.linalg.norm(delta[i])); actualnorm=float(np.linalg.norm(actual_delta)); oldnorm=float(np.linalg.norm(old_delta))
                            denom=actualnorm*nomnorm
                            meta[i].update(operator_version=neighbour_cost.ALGORITHM,
                                anchor_sha256=hashlib.sha256(anchors[i].astype('<f4',copy=False).tobytes()).hexdigest(),
                                nearest_bf16_sha256=hashlib.sha256(nearest.astype('<u2',copy=False).tobytes()).hexdigest(),
                                candidate_bf16_sha256=hashlib.sha256(bits.astype('<u2',copy=False).tobytes()).hexdigest(),
                                flip_count=len(outcome['flips']),flip_indices=outcome['flips'],solver_end_reason=outcome['status'],
                                repair_l2=float(np.linalg.norm(q-q0)),anchor_distance_nearest=float(np.linalg.norm(q0-anchor)),
                                anchor_distance_final=float(np.linalg.norm(q-anchor)),nominal_delta_norm=nomnorm,
                                nearest_delta_norm=oldnorm,actual_vs_nominal_norm=None if nomnorm==0 else actualnorm/nomnorm,
                                actual_vs_nearest_norm=None if oldnorm==0 else actualnorm/oldnorm,
                                relative_norm_change_from_nearest=None if oldnorm==0 else (actualnorm-oldnorm)/oldnorm,
                                nearest_nominal_cosine=None if oldnorm*nomnorm==0 else float(np.dot(old_delta,delta[i])/(oldnorm*nomnorm)),
                                actual_nominal_cosine=None if denom==0 else float(np.dot(actual_delta,delta[i])/denom))
                            category={5:'A',6:'A',9:'Z',10:'Z',11:'N',12:'N',15:'S',16:'S',17:'SZ',18:'SZ'}[ci]
                            if sign==1:
                                pairs[(category,i)]=(old_delta.copy(),actual_delta.copy(),nomnorm)
                            else:
                                before,after,pairnorm=pairs[(category,i)]
                                pairscale=2*pairnorm
                                meta[i].update(pair_antisymmetry_nearest=None if pairscale==0 else float(np.linalg.norm(before+old_delta)/pairscale),
                                               pair_antisymmetry_final=None if pairscale==0 else float(np.linalg.norm(after+actual_delta)/pairscale))
                            selected.append(bits)
                        selected_bits=np.stack(selected).astype('<u2',copy=False)
                        replacement=torch.from_numpy(selected_bits.view(np.int16)).to(anchor_tensor.device).view(torch.bfloat16)
                    logits, states, evidence = forward(model, prepare(batch, view), replacement)
                    if not bitwise_equal(states[:, 0], replacement):
                        raise ValueError('written state differs from replacement')
                    if ci in (7, 8) and (not bitwise_equal(states, base[view][1]) or not bitwise_equal(logits, base[view][0])):
                        raise ValueError('self did not reproduce baseline bitwise')
                    actual = numpy_state(states[:, 0])
                    actual_norm = np.linalg.norm(actual - recipient, axis=1)
                    if ci in (5, 6, 15, 16):
                        targets[ci] = actual_norm
                    if delta is not None:
                        actual_scores = np.stack([operator.score(h) for h in actual])
                        for i in range(len(batch)):
                            errs = np.abs(actual_scores[i] - target[i])
                            ref_index = {9: 5, 10: 6, 11: 5, 12: 6, 17: 15, 18: 16}.get(ci)
                            refnorm = None if ref_index is None else float(targets[ref_index][i])
                            rel = None if refnorm is None or refnorm == 0 else abs(float(actual_norm[i]) - refnorm) / refnorm
                            norm_ok = None if refnorm is None else (float(actual_norm[i]) == 0 if refnorm == 0 else rel <= .10)
                            meta[i].update(target_source=float(target[i, 0]), target_assertion=float(target[i, 1]),
                                coordinate_error_source=float(errs[0]), coordinate_error_assertion=float(errs[1]),
                                intended_delta_norm=float(np.linalg.norm(delta[i])), actual_delta_norm=float(actual_norm[i]),
                                target_operation_actual_norm=refnorm, relative_norm_error=rel,
                                coordinate_ok=bool(errs[0] / gS <= .02 and errs[1] / gA <= .02), norm_ok=norm_ok)
                actual_states = numpy_state(states[:, 0])
                bits = states.detach().cpu().contiguous().view(torch.uint16).numpy()
                array[index:index + len(batch)] = bits
                for i, group in enumerate(batch):
                    h = actual_states[i]
                    actual_score = operator.score(h)
                    rec = l8[view][i]
                    row = dict(index=index, model_id=f'{arm}-{seed}', training_seed=seed, arm=arm,
                        source_group_id=group['source_group_id'], label=group['label'], view=view, condition=condition,
                        donor_view=donor, recipient_view=view, batch_index=batch_index, position=i, batch_offset=i,
                        prompt_token_position=evidence['prompt_token_positions'][i],
                        prompt_physical_last_position=evidence['prompt_physical_last_position'],
                        target_source=None, target_assertion=None, coordinate_error_source=None, coordinate_error_assertion=None,
                        intended_delta_norm=None, actual_delta_norm=float(np.linalg.norm(h - rec)),
                        target_operation_actual_norm=None, relative_norm_error=None, coordinate_ok=None, norm_ok=None,
                        hook_layer_path='model.language_model.layers.7', hook_layer_calls=evidence['hook_layer_calls'], hook_norm_calls=evidence['hook_norm_calls'],
                        actual_source=float(actual_score[0]), actual_assertion=float(actual_score[1]), gS=gS, gA=gA,
                        recipient_norm=float(np.linalg.norm(rec)), natural_pair_delta_norm=float(pair_norm[i]),
                        donor_distance=None if donor is None else float(np.linalg.norm(l8[donor][i] - h)),
                        written_norm=float(np.linalg.norm(h)), written_rms=float(np.sqrt(np.mean(h*h))))
                    row.update(meta[i])
                    a, b = map(float, logits[i].cpu().tolist())
                    writer.writerow([index, a, b, b - a])
                    rowfile.write(json.dumps(row, allow_nan=False, separators=(',', ':')) + '\n')
                    index += 1
    if index != count:
        raise ValueError('incomplete model output')
    array.flush()
    del array
    marker.unlink()
    return paths


def numerical_summary(rows):
    """Pool both directions within category without discarding failure rows."""
    categories = {
        'assertion': (5, 6), 'random_a': (9, 10), 'neutral_a': (11, 12),
        'source': (15, 16), 'source_null': (17, 18)}
    result = {}
    for category, indices in categories.items():
        subset = [r for r in rows if r['condition'] in (CONDITIONS[i] for i in indices)]
        if not subset or any(r['coordinate_ok'] is None for r in subset):
            raise ValueError('missing applicable numerical checks')
        matched = category in ('random_a', 'neutral_a', 'source_null')
        if any((r['norm_ok'] is None) == matched for r in subset):
            raise ValueError('incorrect norm applicability')
        failures = sum(not r['coordinate_ok'] or (matched and not r['norm_ok']) for r in subset)
        result[category] = {'rows': len(subset), 'failures': failures, 'failure_rate': failures / len(subset),
                            'engineering_pass': failures / len(subset) <= .01}
    return result
