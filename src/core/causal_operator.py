"""Frozen raw-space intervention primitives; not an extraction entry point."""
import hashlib

import numpy as np


class Operator:
    def __init__(self, source, assertion):
        self.probes = (source, assertion)
        rows = []
        for probe in self.probes:
            zero = np.asarray(probe['zero'], dtype=bool)
            row = np.zeros_like(np.asarray(probe['coef'], dtype=np.float64))
            np.divide(probe['coef'], probe['std'], out=row, where=~zero)
            rows.append(row)
        self.v = np.stack(rows)
        self.gram = self.v @ self.v.T

    def score(self, h):
        h = np.asarray(h, dtype=np.float64)
        scores = []
        for probe in self.probes:
            zero = np.asarray(probe['zero'], dtype=bool)
            x = np.zeros_like(h)
            np.divide(h - probe['mean'], probe['std'], out=x, where=~zero)
            scores.append(x @ probe['coef'] + probe['intercept'])
        return np.asarray(scores)

    def delta(self, target):
        return self.v.T @ np.linalg.solve(self.gram, np.asarray(target, dtype=np.float64))

    def null(self, z):
        z = np.asarray(z, dtype=np.float64)
        return z - self.delta(self.v @ z)

    def direction(self, z, norm):
        if norm == 0:
            return np.zeros_like(np.asarray(z, dtype=np.float64))
        projected = self.null(z)
        length = np.linalg.norm(projected)
        if length == 0:
            raise ValueError('undefined control direction')
        return projected / length * norm

    def random_direction(self, arm, seed, group, purpose, norm):
        key = f'readout-causal-null-v1|{arm}|{seed}|{group}|{purpose}'
        integer = int.from_bytes(hashlib.sha256(key.encode('utf-8')).digest()[:16], 'big')
        z = np.random.Generator(np.random.PCG64(integer)).standard_normal(self.v.shape[1])
        direction = self.direction(z, 1.0) if norm else np.zeros_like(z)
        digest = hashlib.sha256(direction.astype('<f8').tobytes()).hexdigest() if norm else None
        return direction * norm, integer, digest

    def assertion_delta(self, recipient, donor):
        return self.delta([0, self.score(donor)[1] - self.score(recipient)[1]])
