"""Bridge input hashing, fixed schedule, sparse candidate patch and strict gates."""
import hashlib
import json
import struct
import numpy as np

MODELS = ('A0', *(f'{arm}-{seed}' for seed in (20261111, 20261112, 20261113) for arm in ('C', 'T', 'N')))
GROUPS = (0, 1, 2, 3, 300, 301, 302, 303)
NAMES = ('input_ids', 'attention_mask', 'image_grid_thw', 'pixel_values')
ACTUAL_NAMES = (*NAMES, 'mm_token_type_ids')
MM_TOKEN_IDS = {'image_ids': [248056], 'video_ids': [248057], 'audio_ids': [None]}

def jobs():
    for model in MODELS:
        for recipient in ('REAL', 'FAKE'):
            for start in (0, 4):
                yield model, recipient, GROUPS[start:start+4], 'natural', None, None, None
    for model in MODELS:
        for kind in ('self', 'F', 'Q', 'random'):
            for recipient in ('REAL', 'FAKE'):
                for start in (0, 4):
                    for layer in ('L8', 'L16'):
                        for dose, sign in ((None, None),) if kind in ('self', 'F') else ((d, s) for d in (14, 16) for s in (-1, 1)):
                            yield model, recipient, GROUPS[start:start+4], kind, layer, dose, sign

def input_hashes(inputs):
    if set(inputs) != set(ACTUAL_NAMES):
        raise ValueError('processor tensor names differ from frozen five-key contract')
    arrays = {name: np.ascontiguousarray(inputs[name]) for name in ACTUAL_NAMES}
    ids = arrays['input_ids']; actual_mm = arrays['mm_token_type_ids']
    if actual_mm.shape != ids.shape or actual_mm.dtype != ids.dtype:
        raise ValueError('mm_token_type_ids shape or dtype differs from input_ids')
    expected_mm = np.zeros_like(ids)
    expected_mm[np.isin(ids, MM_TOKEN_IDS['image_ids'])] = 1
    expected_mm[np.isin(ids, MM_TOKEN_IDS['video_ids'])] = 2
    # This frozen Qwen3VLProcessor has audio_ids=[None], so no integer input ID matches.
    if not np.array_equal(actual_mm, expected_mm):
        raise ValueError('mm_token_type_ids reconstruction mismatch')
    actual_meta = {n: {'dtype': a.dtype.str, 'shape': list(a.shape), 'sha256': hashlib.sha256(a.tobytes()).hexdigest()} for n, a in arrays.items()}
    meta = {n: actual_meta[n] for n in NAMES}
    legacy = hashlib.sha256(json.dumps(meta, ensure_ascii=True, separators=(',', ':')).encode()).hexdigest()
    h = hashlib.sha256(b'BATCHINPUTv1' + struct.pack('<I', len(arrays)))
    for name in sorted(arrays, key=lambda x: x.encode('utf8')):
        a = arrays[name]
        if a.dtype.hasobject or a.dtype.byteorder == '>':
            raise ValueError('processor tensor must be non-object little endian')
        n, dtype = name.encode('utf8'), a.dtype.str.encode('ascii')
        payload = a.tobytes(order='C')
        h.update(struct.pack('<I', len(n)) + n + struct.pack('<I', len(dtype)) + dtype + struct.pack('<I', a.ndim))
        h.update(b''.join(struct.pack('<Q', x) for x in a.shape))
        h.update(struct.pack('<Q', len(payload)) + payload)
    return meta, actual_meta, legacy, h.hexdigest()

def candidate(parent, index, patches):
    vector = np.array(parent[tuple(index)], dtype='<u2', copy=True)
    slot = int(np.ravel_multi_index(tuple(index), parent.shape[:-1]))
    matches = [x for x in patches if x['slot'] == slot]
    if matches and matches[0]['index'] != list(index): raise ValueError('patch slot/index mismatch')
    if len(matches) > 1:
        raise ValueError('duplicate patch')
    if matches:
        p = matches[0]['patch']; coords = [p['i'], p['j']]
        if not 0 <= coords[0] < coords[1] < vector.size: raise ValueError('invalid patch coordinates')
        if hashlib.sha256(vector.tobytes()).hexdigest() != p['base_vector_sha256'] or vector[coords].tolist() != p['old_bits']:
            raise ValueError('patch base mismatch')
        vector[coords] = p['new_bits']
        if hashlib.sha256(vector.tobytes()).hexdigest() != p['final_vector_sha256']:
            raise ValueError('patch final mismatch')
    return vector

def gate(kind, observed, logits, old, old_logits, target=None, prewrite=None):
    if not np.isfinite(logits).all() or not np.isfinite(old_logits).all():
        return 'nonfinite_logits'
    # BF16 exponent 255 represents infinities and NaNs.
    if np.any((observed & 0x7f80) == 0x7f80) or (prewrite is not None and np.any((prewrite & 0x7f80) == 0x7f80)):
        return 'nonfinite_states'
    if kind == 'natural':
        if not np.array_equal(observed, old): return 'natural_bits_mismatch'
        if np.any(np.abs(logits.astype(np.float64)-old_logits.astype(np.float64)) > 1e-5): return 'natural_logits_mismatch'
    else:
        if not np.array_equal(prewrite, old[:, 0]): return 'prewrite_mismatch'
        if not np.array_equal(observed[:, 0], target): return 'writeback_mismatch'
        if kind == 'self':
            if not np.array_equal(observed[:, 1], old[:, 1]): return 'self_final_mismatch'
            if np.any(np.abs(logits.astype(np.float64)-old_logits.astype(np.float64)) > 1e-5): return 'self_logits_mismatch'
    return None
