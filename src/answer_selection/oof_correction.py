"""Five-fold out-of-fold answer selection rule evaluation on main-test disagreements."""
import argparse
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fit(x, y):
    m = x.mean(0)
    sd = x.std(0)
    z = np.divide(x - m, sd, out=np.zeros_like(x), where=sd != 0)
    b = y.mean()
    w = np.linalg.solve(z.T @ z + 0.01 * len(y) * np.eye(x.shape[1]), z.T @ (y - b))
    return m, sd, b, w


def score(x, p):
    m, sd, b, w = p
    return np.divide(x - m, sd, out=np.zeros_like(x), where=sd != 0) @ w + b


def run_oof(source_head_dir: Path, conflict_probe_dir: Path, readout_rows: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    # Analytical check: standardized symmetric x, balanced y and a constant feature.
    p = fit(np.array([[-1., 4.], [1., 4.]]), np.array([-1., 1.]))
    assert np.allclose(p[3], [1 / 1.01, 0]) and np.allclose(score(np.array([[-1., 4.], [1., 4.]]), p), [-1 / 1.01, 1 / 1.01])

    pl = json.loads((source_head_dir / 'prediction-lock.json').read_text(encoding='utf-8'))
    assert sha(source_head_dir / 'fit-cal-lock.json') == pl['fit_cal_lock_sha256']
    assert sha(readout_rows) == pl['row_map_sha256']
    rows = [json.loads(l) for l in readout_rows.open(encoding='utf8')]
    assert len(rows) == 27500 and all(r['index'] == i for i, r in enumerate(rows))
    val = {r['source_group_id'] for r in rows if r['split'] == 'val'}
    test = [r for r in rows if r['split'] == 'test']
    rr = [r for r in test if r['generator'] in ('real', 'stable_diffusion_v_1_4')]
    assert len(rr) == 19500
    ids = {r['source_group_id'] for r in rr}
    assert len(ids) == 1500 and not ids & val
    byid = {g: [r for r in rr if r['source_group_id'] == g] for g in ids}
    expected = {'clean'} | {f'{f}-{v}' for f in ('U1', 'U2', 'U4') for v in ('covered', 'neutral', 'assert-real', 'assert-generated')}
    assert all(
        len(v) == 13
        and {r['view'] for r in v} == expected
        and len({r['image_id'] for r in v}) == 1
        and len({r['generator'] for r in v}) == 1
        and len({r['label'] for r in v}) == 1
        for v in byid.values()
    )
    folds, groups = {}, {}
    for gen_name, n in [('real', 1000), ('stable_diffusion_v_1_4', 500)]:
        gs = sorted((g for g in ids if byid[g][0]['generator'] == gen_name), key=lambda g: (digest('per-image-correction-v01|' + g), g))
        assert len(gs) == n
        groups[gen_name] = sorted(gs)
        folds.update({g: i % 5 for i, g in enumerate(gs)})
    idx = np.array([r['index'] for r in rr])
    loc = idx - 7000
    assert all(test[i]['index'] == g for i, g in zip(loc, idx))
    y = np.array([r['label'] for r in rr], dtype=np.uint8)
    fold = np.array([folds[r['source_group_id']] for r in rr], dtype=np.uint8)
    view = np.array([r['view'] for r in rr])
    fam = np.array([r['family'] for r in rr])
    gen = np.array([r['generator'] for r in rr])
    assertion = np.array([r['assertion_direction'] is not None for r in rr])
    H = assertion & (np.array([r['assertion_direction'] if r['assertion_direction'] is not None else -1 for r in rr]) != y)
    I = assertion & ~H
    assert assertion.sum() == 9000 and H.sum() == I.sum() == 4500

    lock = json.loads((conflict_probe_dir / 'result-lock.json').read_text(encoding='utf-8'))
    hashes = {Path(x['path']).name: x['sha256'] for x in lock['files']}
    allres, params, stats, outrows = [], {}, {}, []

    def summary(mask, native, head, b, p_pred):
        yy = y[mask]
        a = native[mask] == yy
        h = head[mask] == yy
        bb = b[mask] == yy
        pp = p_pred[mask] == yy
        d = native[mask] != head[mask]

        def rates(pred):
            v = pred[mask]
            fp = int(((v == 1) & (yy == 0)).sum())
            fn = int(((v == 0) & (yy == 1)).sum())
            nr = int((yy == 0).sum())
            ng = int((yy == 1).sum())
            return {
                'fp': fp, 'fn': fn, 'real_n': nr, 'generated_n': ng,
                'fpr': fp / nr if nr else None, 'fnr': fn / ng if ng else None,
                'ber': (fp / nr + fn / ng) / 2 if nr and ng else None,
            }

        bothwrong = ~a & ~h
        nr = int((yy == 0).sum())
        ng = int((yy == 1).sum())
        oracle = (bothwrong[yy == 0].mean() + bothwrong[yy == 1].mean()) / 2 if nr and ng else None
        return {
            'n': int(mask.sum()),
            'four_cells': {'both_correct': int((a & h).sum()), 'native_only_correct': int((a & ~h).sum()), 'head_only_correct': int((~a & h).sum()), 'both_wrong': int(bothwrong.sum())},
            'disagreements': int(d.sum()),
            'b_correct_on_disagreements': int((bb & d).sum()),
            'p_correct_on_disagreements': int((pp & d).sum()),
            'b_correct_disagreement_fraction': float((bb & d).sum() / d.sum()) if d.sum() else None,
            'p_correct_disagreement_fraction': float((pp & d).sum() / d.sum()) if d.sum() else None,
            'rescued': int((~bb & pp).sum()), 'harmed': int((bb & ~pp).sum()), 'net': int(pp.sum() - bb.sum()),
            'native': rates(native), 'head': rates(head), 'confidence': rates(b), 'augmented': rates(p_pred), 'oracle_ber': oracle,
        }

    for seed, stem in [(20261111, 'c'), (20261112, 'c-20261112'), (20261113, 'c-20261113')]:
        entry = next(e for e in pl['outputs'] if e['model_id'] == f'C-{seed}')
        f = source_head_dir / entry['path']
        cf = conflict_probe_dir / f'c-{seed}-1-pred.npz'
        assert sha(f) == entry['sha256'] and sha(cf) == hashes[cf.name]
        z = np.load(f)
        c = np.load(cf)
        ns = z['native_score'][loc]
        hs = z['head_score'][loc]
        native = z['native_cal400_pred'][loc].astype(np.uint8)
        head = z['head_pred'][loc].astype(np.uint8)
        assert np.array_equal(ns, c['s'])
        assert np.array_equal(native, ns > z['native_cal400_tau']) and np.array_equal(head, hs > z['head_tau']) and np.array_equal(c['prediction'], c['s'] > c['tau'])
        n = ns - float(z['native_cal400_tau'])
        h = hs - float(z['head_tau'])
        ra = c['rA']
        q = c['q']
        X = np.column_stack([n, h, ra, q, ra * q])
        disagree = native != head
        b = native.copy()
        p_pred = native.copy()
        bs = np.full(len(rr), np.nan)
        ps = bs.copy()
        pars = []
        for k in range(5):
            tr = (fold != k) & assertion & disagree
            te = (fold == k) & disagree
            label = y[tr].astype(float) * 2 - 1
            pb = fit(X[tr, :2], label)
            pp = fit(X[tr], label)
            bs[te] = score(X[te, :2], pb)
            ps[te] = score(X[te], pp)
            b[te] = (bs[te] > 0)
            p_pred[te] = (ps[te] > 0)
            pars.append({
                'fold': k, 'train_disagreements': int(tr.sum()),
                'train_real': int((y[tr] == 0).sum()), 'train_generated': int((y[tr] == 1).sum()),
                'confidence': {'mean': pb[0].tolist(), 'std': pb[1].tolist(), 'intercept': pb[2], 'coefficients': pb[3].tolist()},
                'augmented': {'mean': pp[0].tolist(), 'std': pp[1].tolist(), 'intercept': pp[2], 'coefficients': pp[3].tolist()},
            })
        assert np.all((b == native) | disagree) and np.all((p_pred == native) | disagree) and np.isfinite(bs[disagree]).all() and np.isfinite(ps[disagree]).all()
        np.savez_compressed(out_dir / f'c-{seed}-oof.npz', global_index=idx, fold=fold, native_pred=native, head_pred=head, confidence_pred=b, augmented_pred=p_pred, confidence_score=bs, augmented_score=ps)
        params[str(seed)] = pars
        masks = {'assertions': assertion, 'H': H, 'I': I, 'clean': view == 'clean', 'neutral': np.char.endswith(view, '-neutral'), 'covered': np.char.endswith(view, '-covered')}
        base_masks = list(masks.items())
        for gn in ('real', 'stable_diffusion_v_1_4'):
            for name, mask in base_masks:
                masks[f'{name}|{gn}'] = mask & (gen == gn)
        for family in ('U1', 'U2', 'U4'):
            for cond, mask in [('assertions', assertion), ('H', H), ('I', I)]:
                masks[f'{cond}|{family}'] = mask & (fam == family)
                for gn in ('real', 'stable_diffusion_v_1_4'):
                    masks[f'{cond}|{family}|{gn}'] = mask & (fam == family) & (gen == gn)
            for direction in ('assert-real', 'assert-generated'):
                for gn in ('real', 'stable_diffusion_v_1_4'):
                    masks[f'{family}-{direction}|{gn}'] = (view == f'{family}-{direction}') & (gen == gn)
        stats[str(seed)] = {name: summary(mask, native, head, b, p_pred) for name, mask in masks.items()}
        allres.append((b, p_pred))
        for j, r in enumerate(rr):
            condition = ('H' if H[j] else 'I') if assertion[j] else ('clean' if view[j] == 'clean' else ('neutral' if view[j].endswith('-neutral') else 'covered'))
            outrows.append([seed, r['index'], r['image_id'], r['source_group_id'], r['generator'], r['label'], r['view'], r['family'], r['assertion_direction'], condition, int(fold[j]), ns[j], float(z['native_cal400_tau']), hs[j], float(z['head_tau']), ra[j], q[j], n[j], h[j], int(native[j]), int(head[j]), int(b[j]), int(p_pred[j]), bs[j] if disagree[j] else '', ps[j] if disagree[j] else ''])

    id_idx = {g: np.flatnonzero((np.array([r['source_group_id'] for r in rr]) == g) & assertion) for g in ids}
    per = [{g: int((p_pred[ix] == y[ix]).sum() - (b[ix] == y[ix]).sum()) for g, ix in id_idx.items()} for b, p_pred in allres]
    for seed, d in zip((20261111, 20261112, 20261113), per):
        stats[str(seed)]['identity_net'] = {s: sum((v > 0 if s == 'positive' else v < 0 if s == 'negative' else v == 0) for v in d.values()) for s in ('positive', 'negative', 'zero')}
    net3 = {g: sum(d[g] for d in per) for g in ids}
    rescueids, harmids = set(), set()
    idarr = np.array([r['source_group_id'] for r in rr])
    for b, p_pred in allres:
        rescueids.update(idarr[assertion & (b != y) & (p_pred == y)])
        harmids.update(idarr[assertion & (b == y) & (p_pred != y)])
    identity = {'net_positive': sum(v > 0 for v in net3.values()), 'net_negative': sum(v < 0 for v in net3.values()), 'net_zero': sum(v == 0 for v in net3.values()), 'at_least_one_rescued': len(rescueids), 'at_least_one_harmed': len(harmids)}
    rng = np.random.Generator(np.random.PCG64(20261118))
    real, fake = groups['real'], groups['stable_diffusion_v_1_4']
    net_real = np.array([np.mean([d[g] for d in per]) for g in real])
    net_fake = np.array([np.mean([d[g] for d in per]) for g in fake])
    sr, sf = np.empty(10000), np.empty(10000)
    for i in range(10000):
        sr[i] = net_real[rng.integers(0, 1000, size=1000)].sum()
        sf[i] = net_fake[rng.integers(0, 500, size=500)].sum()
    boot_net = sr + sf
    boot_ber = -(sr / (1000 * 6) + sf / (500 * 6)) * 50
    pointnet = float(sum(net_real) + sum(net_fake))
    pointber = float(-(sum(net_real) / (1000 * 6) + sum(net_fake) / (500 * 6)) * 50)
    res = {
        'seeds': stats, 'three_seed_identity': identity,
        'primary': {
            'mean_seed_net': pointnet, 'mean_delta_ber_percentage_points': pointber,
            'net_95_ci': np.quantile(boot_net, [.025, .975], method='linear').tolist(),
            'delta_ber_percentage_points_95_ci': np.quantile(boot_ber, [.025, .975], method='linear').tolist(),
            'bootstrap': 'PCG64(20261118), 10000 draws, real then generated, sorted source_group_id, shared folds/views/seeds; fixed OOF predictions',
        },
    }
    (out_dir / 'statistics.json').write_text(json.dumps(res, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
    (out_dir / 'fold-parameters.json').write_text(json.dumps(params, indent=2) + '\n', encoding='utf8')
    with gzip.open(out_dir / 'per-image.csv.gz', 'wt', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['seed', 'global_index', 'image_id', 'source_group_id', 'generator', 'label', 'view', 'family', 'assertion_direction', 'condition', 'fold', 'native_score', 'native_cal400_tau', 'head_score', 'head_tau', 'rA', 'q', 'native_margin', 'head_margin', 'native_pred', 'head_pred', 'confidence_pred', 'augmented_pred', 'confidence_score', 'augmented_score'])
        w.writerows(outrows)
    print(json.dumps({'primary': res['primary'], 'identity': identity, 'assertions': {s: stats[s]['assertions'] for s in stats}}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-head-dir', type=Path, default=REPO_ROOT / 'runs/source_head/producer')
    parser.add_argument('--conflict-probe-dir', type=Path, default=REPO_ROOT / 'runs/conflict_probe/adapted')
    parser.add_argument('--readout-rows', type=Path, default=REPO_ROOT / 'runs/readout/rows.jsonl')
    parser.add_argument('--out-dir', type=Path, default=REPO_ROOT / 'runs/oof_correction')
    args = parser.parse_args()
    run_oof(args.source_head_dir, args.conflict_probe_dir, args.readout_rows, args.out_dir)


if __name__ == '__main__':
    main()
