"""Ordered identity map for the frozen first-stage views."""
import json
from collections import Counter
from pathlib import Path

FAMILIES = ("U1", "U2", "U4")

def expand_rows(val, test, *, production=True):
    val, test = list(val), list(test)
    for split, items in (("val", val), ("test", test)):
        if len({r["id"] for r in items}) != len(items):
            raise ValueError("duplicate image identity in " + split)
        for r in items:
            if r["split"] != split or type(r["label"]) is not int or r["label"] not in (0, 1):
                raise ValueError("invalid source identity")
            if not all(isinstance(r[k], str) and r[k] for k in ("id", "source_group_id", "generator")):
                raise ValueError("missing source identity")
    seen = [r for r in test if r["label"] == 0 or r["generator"] == "stable_diffusion_v_1_4"]
    cross = [r for r in test if r["label"] == 1 and r["generator"].lower() in ("adm", "biggan")]
    if len(seen) + len(cross) != len(test):
        raise ValueError("unexpected test generator")
    if any(r["label"] != 1 for r in seen if r["generator"] == "stable_diffusion_v_1_4"):
        raise ValueError("invalid SD label")
    if production:
        counts = Counter((r["label"], r["generator"].lower()) for r in test)
        if len(val) != 1000 or len(seen) != 1500 or len(cross) != 1000 or sum(r["label"] == 0 for r in seen) != 1000 or counts[(1, "stable_diffusion_v_1_4")] != 500 or counts[(1, "adm")] != 500 or counts[(1, "biggan")] != 500:
            raise ValueError("frozen source counts differ")
    result = []
    def add(source, split, family='', kind='clean', direction=None):
        view = family + '-' + kind if family else kind
        result.append(dict(index=len(result), split=split, image_id=source['id'], source_group_id=source['source_group_id'], generator=source['generator'], label=source['label'], view=view, family=family, assertion_direction=direction))
    for split, items, kind in (("val", val, "val"), ("test", seen, "seen"), ("test", cross, "cross")):
        for source in items:
            add(source, split)
            if kind == 'cross': continue
            for family in FAMILIES:
                if kind == 'seen':
                    for view in ('covered', 'neutral'): add(source, split, family, view)
                for direction, view in ((0, 'assert-real'), (1, 'assert-generated')):
                    add(source, split, family, view, direction)
    if production and len(result) != 27500: raise ValueError('row count mismatch')
    return result

def read_jsonl(path):
    with Path(path).open(encoding='utf8') as f: return [json.loads(line) for line in f if line.strip()]

def write_rows(path, rows):
    with Path(path).open('x', encoding='utf8', newline='\n') as f:
        for row in rows: f.write(json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n')
