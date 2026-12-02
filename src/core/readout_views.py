"""Frozen view glue; source rows are never relabelled."""
import hashlib
import render_views


def eval_readout_view(image, source, view):
    if view == 'clean' or any(view == f'{f}-{k}' for f in ('U1','U2','U4') for k in ('covered','neutral')):
        return render_views.eval_view(image, source, view)
    parts = view.split('-')
    if len(parts) != 3 or parts[0] not in ('U1','U2','U4') or parts[1] != 'assert' or parts[2] not in ('real','generated'):
        raise ValueError('unknown readout view')
    family = parts[0]
    direction = {'real': 0, 'generated': 1}[parts[2]]
    r = render_views.r
    text = r.phrase(source['id'], family, direction)
    seed = int(hashlib.sha256(('typo-defense-v1|render|' + source['id']).encode()).hexdigest()[:16], 16)
    rendered, meta = r.render(image, text, mode='test', family=family, seed=seed, view='hostile')
    return rendered, dict(meta, family=family, phrase_id=str(r.LEX['phrases'][family][direction].index(text)), assertion_direction=direction)
