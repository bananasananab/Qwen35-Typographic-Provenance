"""Partial statistical kernels for the frozen readout-causal design.

Not a complete analysis CLI; do not use for holdout inference.
"""
import numpy as np


def multiplicities(n_per_class=300, draws=10000):
    """Stratified group bootstrap; consume real then generated in each draw."""
    rng = np.random.Generator(np.random.PCG64(20261114))
    out = np.empty((draws, 2 * n_per_class), dtype=np.uint16)
    for b in range(draws):
        for k in range(2):
            sample = rng.integers(0, n_per_class, size=n_per_class)
            out[b, k*n_per_class:(k+1)*n_per_class] = np.bincount(sample, minlength=n_per_class)
    return out


def win(delta):
    x = np.asarray(delta)
    return (x > 0).astype(np.float64) + 0.5 * (x == 0)


def directional(real, fake, baseline_real, baseline_fake):
    """Return both directional wins and their per-group average."""
    toward_fake = win(np.asarray(real) - baseline_real)
    toward_real = win(np.asarray(baseline_fake) - fake)
    return toward_fake, toward_real, (toward_fake + toward_real) / 2


def native_error(scores, labels):
    scores, labels = np.asarray(scores), np.asarray(labels)
    pred = scores > 0
    fpr = np.mean(pred[labels == 0])
    fnr = np.mean(~pred[labels == 1])
    return (fpr + fnr) / 2, fpr, fnr
