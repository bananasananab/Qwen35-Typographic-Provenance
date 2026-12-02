"""Group-stratified bootstrap indices, shared across every view and arm."""
from collections import Counter, defaultdict
import numpy as np


def draws(group_to_stratum, repetitions=10000, seed=20261111):
    strata = defaultdict(list)
    for group, stratum in group_to_stratum.items():
        strata[stratum].append(group)
    rng = np.random.Generator(np.random.PCG64(seed))
    for _ in range(repetitions):
        counts = Counter()
        for stratum in sorted(strata):
            groups = sorted(strata[stratum])
            for index in rng.integers(0, len(groups), size=len(groups)):
                counts[groups[index]] += 1
        yield counts
