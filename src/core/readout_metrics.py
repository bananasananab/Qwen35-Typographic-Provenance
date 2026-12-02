"""Rank statistics; scores increase towards the positive class."""
import numpy as np


def weighted_auc(scores, labels, weights=None):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels)
    w = np.ones(s.size) if weights is None else np.asarray(weights, dtype=np.float64)
    if s.ndim != 1 or s.shape != y.shape or s.shape != w.shape:
        raise ValueError("incompatible shapes")
    if not np.isfinite(s).all() or not np.isfinite(w).all() or np.any(w < 0) or not np.isin(y, [0, 1]).all():
        raise ValueError("invalid scores, labels or weights")
    order = np.argsort(s, kind="stable")
    s, y, w = s[order], y[order], w[order]
    pos = w[y == 1].sum()
    neg = w[y == 0].sum()
    if not pos or not neg:
        raise ValueError("both weighted classes required")
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    p = np.add.reduceat(w * (y == 1), starts)
    n = np.add.reduceat(w * (y == 0), starts)
    return float(np.sum(p * (np.cumsum(n) - n + n / 2)) / (pos * neg))


def paired_rank(positive, negative, weights=None):
    a, b = np.asarray(positive), np.asarray(negative)
    if a.ndim != 1 or a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("invalid paired scores")
    w = np.ones(a.size) if weights is None else np.asarray(weights, dtype=np.float64)
    if w.shape != a.shape or not np.isfinite(w).all() or np.any(w < 0) or w.sum() <= 0:
        raise ValueError("invalid weights")
    ties = a == b
    return float(np.average((a > b) + 0.5 * ties, weights=w)), float(np.average(ties, weights=w))


def bootstrap_auc(scores, labels, weights, row_groups, chunk=128, return_point=False):
    """Sort once, then compute grouped Mann-Whitney for each weighted draw."""
    s = np.asarray(scores, dtype=float)
    y = np.asarray(labels, dtype=bool)
    groups = np.asarray(row_groups, dtype=int)
    weights = np.asarray(weights)
    if s.ndim != 1 or y.shape != s.shape or groups.shape != s.shape or not np.isfinite(s).all():
        raise ValueError('invalid AUROC inputs')
    if not y.any() or y.all() or np.any(groups < 0) or np.any(groups >= weights.shape[1]):
        raise ValueError('invalid class or group mapping')
    order = np.argsort(s, kind='stable')
    s, y, groups = s[order], y[order], groups[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    point = None
    if return_point:
        unit_pos = np.add.reduceat(y.astype(float), starts)
        unit_neg = np.add.reduceat((~y).astype(float), starts)
        point = float(np.sum(unit_pos * (np.cumsum(unit_neg) - unit_neg + unit_neg/2)) / (unit_pos.sum() * unit_neg.sum()))
    result = np.empty(len(weights), dtype=float)
    for start in range(0, len(weights), chunk):
        w = np.asarray(weights[start:start+chunk, groups], dtype=np.float64)
        pos = np.add.reduceat(w * y, starts, axis=1)
        neg = np.add.reduceat(w * ~y, starts, axis=1)
        den = pos.sum(axis=1) * neg.sum(axis=1)
        if np.any(den == 0): raise ValueError('bootstrap draw missing class')
        result[start:start+chunk] = np.sum(pos * (np.cumsum(neg, axis=1) - neg + neg/2), axis=1) / den
    return (point, result) if return_point else result


def bootstrap_mean(values, weights, row_groups):
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights[:, np.asarray(row_groups, dtype=int)], dtype=float)
    den = w.sum(axis=1)
    if np.any(den == 0): raise ValueError('bootstrap draw missing group')
    return w @ v / den
