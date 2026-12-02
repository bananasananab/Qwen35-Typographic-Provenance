"""Ordered bounded CPU preparation; the GPU model stays in the parent."""
from concurrent.futures import ProcessPoolExecutor
from collections import deque
import multiprocessing as mp

_gate = _fonts = _cache = _pipeline = None

def _init(gate, fonts, cache, pipeline):
    global _gate, _fonts, _cache, _pipeline
    _gate, _fonts, _cache, _pipeline = gate, fonts, cache, pipeline
    from render_entry import activate
    from render_views import configure_fonts
    activate(); configure_fonts(fonts)

def _one(job):
    row, views, records = job
    from render_views import eval_view
    if _cache is not None:
        from score_erase import cached_row
        return list(cached_row(_gate, row, views, eval_view, _cache, _pipeline, records))
    original, _ = _gate.open(row)
    return [(row, view, eval_view(original, row, view)[0]) for view in views]

def ordered(gate, rows, views, fonts, workers, cache=None, pipeline=None, records=None, indices=None):
    if workers not in (1, 4, 8): raise ValueError('workers must be 1, 4, or 8')
    jobs = []
    for n, row in enumerate(rows):
        selected = [i for i in range(len(views)) if indices is None or n*len(views)+i in indices]
        if selected:
            jobs.append((row, [views[i] for i in selected], None if records is None else [records[n*len(views)+i] for i in selected]))
    if workers == 1:
        global _gate, _cache, _pipeline
        _gate, _cache, _pipeline = gate, cache, pipeline
        for job in jobs: yield from _one(job)
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn'), initializer=_init, initargs=(gate, fonts, cache, pipeline)) as pool:
        pending = deque(); source = iter(jobs)
        for _ in range(workers*2):
            try: pending.append(pool.submit(_one, next(source)))
            except StopIteration: break
        while pending:
            yield from pending.popleft().result()
            try: pending.append(pool.submit(_one, next(source)))
            except StopIteration: pass
