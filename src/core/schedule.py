"""Fixed, score-independent per-seed training schedule."""
from collections import defaultdict
import random


def make_schedule(rows, seed):
    rng = random.Random(seed)
    order = list(range(len(rows)))
    rng.shuffle(order)
    strata = defaultdict(list)
    for index in order:
        row = rows[index]
        strata[(row['label'], row['source'], row['generator'])].append(index)
    selected = {}
    for key in sorted(strata):
        indices = strata[key][:]
        rng.shuffle(indices)
        if len(indices) % 8:
            raise ValueError(f'Cannot exactly balance selection, family and orientation for {key}: {len(indices)}')
        for position, index in enumerate(indices[:len(indices)//2]):
            family = ('F1', 'F2')[position % 2]
            hostile = (position // 2) % 2 == 0
            selected[index] = {'family': family, 'hostile': hostile,
                               'render_seed': rng.getrandbits(64)}
    return order, selected
