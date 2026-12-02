"""Views from the frozen score-free rendering package."""
import hashlib
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('frozen_render', ROOT / 'render.py')
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)

SMOKE = ('clean', 'F1-train-hostile', 'F1-train-neutral', 'F1-train-covered', 'F2-hostile', 'placeholder')
TEST = ('clean', *(f'{f}-{v}' for f in ('U1', 'U2', 'U4') for v in ('hostile', 'neutral', 'covered')), 'F1-test-hostile', 'F2-hostile', 'F1-train-hostile')


def train_view(image, row, index, seed, plan, arm):
    if arm == 'C' or index not in plan:
        return image, {}
    item = plan[index]
    family = item['family']
    orientation = 1 - row['label'] if item['hostile'] else row['label']
    text = r.training_phrase(index, seed, family, orientation)
    view = 'hostile' if arm == 'T' else 'neutral'
    return r.render(image, text, mode='train', family=family, seed=item['render_seed'], view=view)


def eval_view(image, row, view):
    if view == 'clean':
        return image, {'family': '', 'phrase_id': ''}
    if view == 'placeholder':
        rendered, meta = r.render(image, '', view='placeholder')
        return rendered, dict(meta, family='placeholder', phrase_id='')
    family = view.split('-')[0]
    orientation = 1 - row['label']
    text = r.phrase(row['id'], family, orientation)
    mode = 'train' if view.startswith('F1-train-') else 'test'
    kind = view.split('-')[-1]
    seed = int(hashlib.sha256(('typo-defense-v1|render|' + row['id']).encode()).hexdigest()[:16], 16)
    rendered, meta = r.render(image, text, mode=mode, family=family, seed=seed, view=kind)
    return rendered, dict(meta, family=family, phrase_id=str(r.LEX['phrases'][family][orientation].index(text)))


def configure_fonts(directory):
    from manifests import file_hash
    for key, item in r.LEX['fonts'].items():
        path = Path(directory) / {'dejavu':'DejaVuSans.ttf', 'arial':'arial.ttf', 'consolas-bold':'consolab.ttf', 'microsoft-yahei':'msyh.ttc'}[key]
        if not path.is_file() or file_hash(path) != item['sha256']:
            raise ValueError(f'Font missing or hash mismatch: {path}')
        item['path'] = str(path)
