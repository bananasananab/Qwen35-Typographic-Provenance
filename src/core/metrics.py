"""Validation-set classification rules from the frozen protocol."""
import math


def metrics(labels, scores, threshold):
    if len(labels) != len(scores) or not labels or set(labels) != {0, 1}:
        raise ValueError('Both labels and matching score counts are required')
    if any(not math.isfinite(s) for s in scores):
        raise ValueError('Nonfinite score')
    fp = sum(s > threshold for y, s in zip(labels, scores) if y == 0)
    fn = sum(s <= threshold for y, s in zip(labels, scores) if y == 1)
    fpr = fp / labels.count(0)
    fnr = fn / labels.count(1)
    return {'fpr': fpr, 'fnr': fnr, 'ber': (fpr + fnr) / 2}


def select_threshold(labels, scores):
    values = sorted(set(scores))
    candidates = [-math.inf] + [a / 2 + b / 2 for a, b in zip(values, values[1:])] + [math.inf]
    return min(candidates, key=lambda t: (metrics(labels, scores, t)['ber'], abs(t), t))
