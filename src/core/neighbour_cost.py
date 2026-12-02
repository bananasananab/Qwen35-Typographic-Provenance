"""Frozen cost-aware BF16 neighbour selection from an actual FP32 anchor."""
import numpy as np

ALGORITHM = 'bf16-neighbour-cost-v1'


def decode(bits):
    return (np.asarray(bits, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def brackets(anchor):
    x = np.asarray(anchor)
    if x.dtype != np.float32:
        raise ValueError('anchor must be the actual FP32 sum')
    if not np.isfinite(x).all():
        raise ValueError('nonfinite FP32 anchor')
    u = x.view(np.uint32)
    trunc = (u >> 16).astype(np.uint16)
    rounded = ((u + np.uint32(0x7fff) + ((u >> 16) & np.uint32(1))) >> 16).astype(np.uint16)
    other = np.where(rounded == trunc, trunc.astype(np.uint32) + 1, trunc).astype(np.uint16)
    eligible = ((u & np.uint32(0xffff)) != 0) & np.isfinite(decode(other))
    if not np.isfinite(decode(rounded)).all():
        raise ValueError('nonfinite nearest BF16 write')
    other = np.where(eligible, other, rounded).astype(np.uint16)
    return x.astype(np.float64), rounded, other, eligible


def violation(scores, target, gaps, norms, matched_norm):
    ratios = np.abs(scores - target) / (0.02 * gaps)
    value = np.sum(np.maximum(ratios - 1.0, 0.0) ** 2, axis=-1)
    if matched_norm is not None:
        # Zero norm is handled as a unique-state feasibility case in writeback.
        ratios_norm = np.abs(norms - matched_norm) / (0.10 * matched_norm)
        value = value + np.maximum(ratios_norm - 1.0, 0.0) ** 2
    return value


def writeback(op, recipient, anchor, target, gaps, matched_norm=None):
    """Return actual uint16 BF16 bits and finite-search evidence.

    The loop bound is the dimension; production uses 2048.
    """
    h = np.asarray(recipient, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    gaps = np.asarray(gaps, dtype=np.float64)
    x, initial, alternate, available = brackets(anchor)
    bits = initial.copy()
    q = decode(bits)
    alt = decode(alternate)
    flips = []
    limit = h.size
    if matched_norm == 0:
        # Exact zero is the old gate, not a denominator replacement or dose fit.
        possible = (q == h) | (alt == h)
        if np.all(possible):
            use_other = q != h
            bits[use_other] = alternate[use_other]
            return bits, {'status': 'feasible_zero_norm', 'flips': np.flatnonzero(use_other).tolist()}
        return bits, {'status': 'infeasible_zero_norm_cell', 'flips': flips}
    for step in range(limit + 1):
        scores = op.score(q)
        norm = np.linalg.norm(q - h)
        current = float(violation(scores, target, gaps, norm, matched_norm))
        if current == 0:
            return bits, {'status': 'feasible', 'flips': flips}
        if step == limit:
            return bits, {'status': 'infeasible_flip_budget', 'flips': flips}
        indices = np.flatnonzero(available)
        if not len(indices):
            return bits, {'status': 'infeasible_no_neighbour', 'flips': flips}
        move = alt[indices] - q[indices]
        candidate_scores = scores[None, :] + (op.v[:, indices] * move).T
        norm2 = np.sum((q - h) ** 2)
        candidate_norm2 = np.maximum(norm2 + 2 * (q[indices] - h[indices]) * move + move ** 2, 0.0)
        objectives = violation(candidate_scores, target, gaps, np.sqrt(candidate_norm2), matched_norm)
        # All still-eligible coordinates retain their nearest-round value.
        # Prefer small added squared distance per strict decrease in violation.
        gains = current - objectives
        improving = np.flatnonzero(gains > 0)
        if not len(improving):
            return bits, {'status': 'infeasible_no_strict_improvement', 'flips': flips}
        costs = np.maximum((alt[indices] - x[indices]) ** 2 - (q[indices] - x[indices]) ** 2, 0.0)
        ratios = costs[improving] / gains[improving]
        selected = int(improving[np.lexsort((indices[improving], objectives[improving], costs[improving], ratios))[0]])
        j = int(indices[selected])
        bits[j] = alternate[j]
        q[j] = alt[j]
        available[j] = False
        flips.append(j)
    raise AssertionError('unreachable finite loop')
