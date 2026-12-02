import hashlib, json

def digest(value):
    if hasattr(value, "contiguous"):
        value = value.contiguous().cpu().numpy().tobytes()
    return hashlib.sha256(value).hexdigest()

def schedule_hash(rows, seed):
    from schedule import make_schedule
    order, selected = make_schedule(rows, seed)
    return digest(json.dumps([order, selected], sort_keys=True, separators=(",", ":")).encode())

def validate_inputs(inputs, count):
    import torch
    ids, mask, grids, pixels = (inputs[k] for k in ("input_ids", "attention_mask", "image_grid_thw", "pixel_values"))
    if ids.ndim != 2 or ids.shape[0] != count or mask.shape != ids.shape or not torch.all(mask == 1): raise ValueError("padding or attention mismatch")
    if grids.tolist() != [[1,28,28]] * count or pixels.ndim != 2 or pixels.shape != (784*count,1536) or str(pixels.dtype) != "torch.float32" or not torch.isfinite(pixels).all(): raise ValueError("grid or pixel shape/dtype/finite mismatch")
    if str(ids.dtype) != "torch.int64" or str(mask.dtype) != "torch.int64" or not torch.all((ids == 248056).sum(dim=1) == 196): raise ValueError("token mismatch")
    return [dict(input_ids_sha256=digest(ids[i]), attention_sha256=digest(mask[i]), processor_pixels_sha256=digest(pixels[i*784:(i+1)*784]), grid=grids[i].tolist()) for i in range(count)]

def validate_schedule(rows, expected):
    actual = {str(seed): schedule_hash(rows, seed) for seed in (20261111, 20261112, 20261113)}
    if actual != expected: raise ValueError('schedule mismatch')
    return actual
