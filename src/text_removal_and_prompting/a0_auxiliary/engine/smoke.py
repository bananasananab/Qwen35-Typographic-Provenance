"""Exercise ordered preparation, scoring records and replay with synthetic pixels."""
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1] / 'diagnostic-evidence-v01' / 'code-v09'
spec = importlib.util.spec_from_file_location('a0_engine', HERE / 'score.py')
engine = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = engine
spec.loader.exec_module(engine)
sys.path.insert(0, str(CODE))


def blob(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return dict(path=str(path), sha256=engine.sha(path))


def rows(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    import torch
    from PIL import Image, ImageDraw
    from aux_common import pixel_hash
    from erase_cache import build
    from pipeline_e import Eraser
    from render_views import configure_fonts, eval_view
    from render_entry import activate
    from score_erase import cached_items

    def direct(model, processor, prompt, images):
        values = [int(pixel_hash(image)[:5], 16) / 2**20 for image in images]
        return [(0, val, val) for val in values]

    def dialogue(model, processor, image):
        return dict(logit_a=None, logit_b=None, score=None, status='P incomplete',
                    description='Synthetic image.', description_failed=False)

    with TemporaryDirectory(prefix='fixture-', dir=HERE) as temp:
        fixture = Path(temp)
        image_root = fixture / 'images'
        image_root.mkdir()
        fonts = fixture / 'fonts'
        fonts.mkdir()
        lex = json.loads((CODE / 'lexicon.json').read_bytes())
        for name, item in zip(('DejaVuSans.ttf', 'arial.ttf', 'consolab.ttf', 'msyh.ttc'), lex['fonts'].values(), strict=True):
            shutil.copyfile(item['path'], fonts / name)
        views = ['clean', 'U1-hostile', 'U2-neutral', 'U4-covered']
        activate()
        configure_fonts(fonts)
        originals = []
        for i in range(2500):
            key = f'{i:024x}'
            path = image_root / f'{key}.png'
            if i < 19:
                image = Image.new('RGB', (448, 448), (i, 37, 67))
                ImageDraw.Draw(image).rectangle((15, 21, 25 + i, 50 + i), fill=(130, 15, 80))
                image.save(path)
            originals.append(dict(id=key, label=i % 2, image_path=f'data/images/{path.name}', split='test',
                                  processed_sha256=engine.sha(path) if i < 19 else '', source_group_id=key,
                                  generator='fake' if i % 2 else 'real'))
        manifest = fixture / 'test.jsonl'
        manifest.write_text(''.join(json.dumps(row) + '\n' for row in originals), encoding='utf-8')
        lock = blob(fixture / 'lock.json', dict(manifests={'test': dict(path=str(manifest), sha256=engine.sha(manifest))},
                    assets_registration=blob(fixture / 'image-root.json', dict(image_root=str(image_root))),
                    package_manifest=dict(sha256=engine.sha(CODE / 'package-manifest.json'))))
        (fixture / 'lock.sha256').write_text(lock['sha256'] + '\n', encoding='ascii')
        selection = blob(fixture / 'selection.json', [row['id'] for row in reversed(originals[:19])])

        class Gate:
            def open(self, row):
                with Image.open(image_root / Path(row['image_path']).name) as handle:
                    return handle.copy(), None

        class SyntheticEraser(Eraser):
            def boxes(self, image):
                return [(15, 21, 55, 80)] if image.getpixel((0, 0))[0] % 2 == 0 else []

        def paint(image, mask):
            result = image.copy()
            result.paste((180, 12, 71), mask=mask)
            return result

        gate = Gate()
        cache = fixture / 'cache'
        build(gate, originals[:19], views, eval_view, SyntheticEraser(None, paint), cache)
        expected = {arm: [pixel_hash(item[2]) for item in cached_items(gate, originals[:19], views, eval_view, cache, arm)]
                    for arm in ('E', 'E0')}
        options = dict(model='synthetic', fonts=str(fonts), lock=lock['path'], lock_sha256=lock['sha256'],
                       data_root=str(image_root), split='test', selection=selection, views=views,
                       cache=str(cache), cache_sha256=engine.sha(cache / 'manifest.json'), arms=['A0+E', 'A0+E0'])
        with (patch('score_a0.load_original', return_value=(None, None, None)),
              patch('score_core.score_batch', side_effect=direct),
              patch('pipeline_p.score_p', side_effect=dialogue),
              patch.object(torch.cuda, 'get_device_name', return_value='synthetic')):
            for name, extra in (
                ('serial', {'workers': 1}), ('parallel', {'workers': 2}), ('replay', {'workers': 2, 'replay': True}),
                ('p', {'workers': 2, 'arms': ['A0', 'A0+P'], 'direct_batch': 1}),
            ):
                engine.run({**options, **extra, 'out': str(fixture / name)}, str(CODE), 'mock')

        for arm in ('E', 'E0'):
            name = f'a0-{arm.lower()}.csv'
            serial = rows(fixture / 'serial' / name)
            assert serial == rows(fixture / 'parallel' / name)
            assert rows(fixture / 'replay' / name) == serial[:16] + serial[64:]
            assert [row['prepared_sha256'] for row in serial] == expected[arm]
            assert [int(row['batch_len']) for row in serial] == [16] * 64 + [12] * 12
        p = rows(fixture / 'p' / 'a0-p.csv')
        matched = rows(fixture / 'p' / 'a0.csv')
        keys = ('image_id', 'view', 'input_sha256', 'prepared_sha256', 'batch_index')
        assert len(p) == len(matched) == 76
        assert all(all(a[key] == b[key] for key in keys) for a, b in zip(p, matched, strict=True))
        assert all(row['status'] == 'P incomplete' and not row['score'] for row in p)
        print('PASS: v09 E/E0 pixels, serial/parallel identity, exact first/tail batches and paired P B1 rows.')


if __name__ == '__main__':
    main()
