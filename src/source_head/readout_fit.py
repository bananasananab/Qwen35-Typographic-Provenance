"""Fold-local standardized ridge with unpenalized intercept."""
import hashlib
import numpy as np


def group_folds(groups, labels, k=5):
    groups, labels = np.asarray(groups), np.asarray(labels)
    if groups.shape != labels.shape or groups.ndim != 1 or not np.isin(labels, [0, 1]).all():
        raise ValueError("invalid group labels")
    mapping = {}
    for group, label in zip(groups, labels):
        if group in mapping and mapping[group] != label:
            raise ValueError("group has inconsistent source labels")
        mapping[group] = label
    folds = {}
    for label in (0, 1):
        ordered = sorted((g for g in mapping if mapping[g] == label), key=lambda g: hashlib.sha256(('post-a0-fold-v1|' + str(g)).encode()).digest())
        folds.update({g: i % k for i, g in enumerate(ordered)})
    return np.array([folds[g] for g in groups])


def fit_path(x, y, lambdas):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if x.ndim != 2 or y.shape != (x.shape[0],) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid training data")
    mean, scale = x.mean(axis=0), x.std(axis=0, ddof=0)
    z = np.divide(x - mean, scale, out=np.zeros_like(x), where=scale != 0)
    intercept = y.mean()
    u, singular, vt = np.linalg.svd(z, full_matrices=False)
    projection = u.T @ (y - intercept)
    models = []
    for lam in lambdas:
        if lam <= 0:
            raise ValueError("ridge penalty must be positive")
        coef = vt.T @ ((singular / (singular**2 + x.shape[0] * lam)) * projection)
        models.append((mean, scale, coef, intercept))
    return models


def predict(model, x):
    mean, scale, coef, intercept = model
    x = np.asarray(x, dtype=np.float64)
    z = np.divide(x - mean, scale, out=np.zeros_like(x), where=scale != 0)
    return z @ coef + intercept

LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1., 10., 100.)


def auc_count2(score, positive):
    """Twice the Mann-Whitney numerator, exactly integer, ties half."""
    score = np.asarray(score, dtype=np.float64)
    positive = np.asarray(positive, dtype=bool)
    if not np.isfinite(score).all() or not positive.any() or positive.all():
        raise ValueError('AUROC requires finite scores and both classes')
    negatives = np.sort(score[~positive])
    positives = score[positive]
    lower = np.searchsorted(negatives, positives, side='left')
    upper = np.searchsorted(negatives, positives, side='right')
    return int(np.sum(lower, dtype=np.int64) * 2 + np.sum(upper-lower, dtype=np.int64))


def choose_lambda(counts):
    """Counts are exact doubled numerators summed over balanced folds/families."""
    if len(counts) != len(LAMBDAS):
        raise ValueError('wrong lambda grid')
    return max((count, lam) for count, lam in zip(counts, LAMBDAS))[1]


def prepare_folds(x, folds):
    """One SVD per fold, reused for all lambdas and all permutation labels."""
    x = np.asarray(x, dtype=np.float64)
    folds = np.asarray(folds)
    parts = []
    for fold in range(5):
        train, test = folds != fold, folds == fold
        if not train.any() or not test.any():
            raise ValueError('empty fold')
        xt = x[train]
        mean, scale = xt.mean(axis=0), xt.std(axis=0, ddof=0)
        z = np.divide(xt-mean, scale, out=np.zeros_like(xt), where=scale != 0)
        u, singular, vt = np.linalg.svd(z, full_matrices=False)
        ztest = np.divide(x[test]-mean, scale, out=np.zeros_like(x[test]), where=scale != 0)
        parts.append((train, test, u, singular, vt, ztest @ vt.T))
    return parts


def cv_scores(parts, labels, lambdas):
    y = np.asarray(labels, dtype=np.float64)
    for train, test, u, singular, vt, ztest_v in parts:
        ytrain = y[train]
        projection = u.T @ (ytrain-ytrain.mean())
        factors = singular[:, None] / (singular[:, None]**2 + train.sum()*np.asarray(lambdas)[None,:])
        yield test, ytrain.mean() + ztest_v @ (factors * projection[:,None])


def train_probe(x, y, folds, families=None, permutations=None):
    """Return fixed-lambda model and CV/permutation diagnostics; no test data."""
    y = np.asarray(y, dtype=float)
    fam = None if families is None else np.asarray(families)
    parts = prepare_folds(x, folds)
    counts = [0] * len(LAMBDAS)
    denominator = None
    for mask, scores in cv_scores(parts, y, LAMBDAS):
        subsets = [np.ones(mask.sum(), dtype=bool)] if fam is None else [fam[mask] == f for f in sorted(set(fam))]
        for select in subsets:
            yy = y[mask][select] == 1
            nden = int(yy.sum() * (~yy).sum())
            if not nden or (denominator is not None and nden != denominator):
                raise ValueError('original-label CV denominators must be equal')
            denominator = nden
            for i in range(len(LAMBDAS)):
                counts[i] += auc_count2(scores[select, i], yy)
    chosen = choose_lambda(counts)
    perm_means = []
    for permuted in ([] if permutations is None else permutations):
        aucs = []
        for mask, scores in cv_scores(parts, permuted, [chosen]):
            subsets = [np.ones(mask.sum(), dtype=bool)] if fam is None else [fam[mask] == f for f in sorted(set(fam))]
            for select in subsets:
                yy = np.asarray(permuted)[mask][select] == 1
                aucs.append(auc_count2(scores[select, 0], yy) / (2 * int(yy.sum()) * int((~yy).sum())))
        perm_means.append(float(np.mean(aucs)))
    model = fit_path(x, y, [chosen])[0]
    return model, {'lambda': chosen, 'cv_integer_count2': counts, 'permutation_auroc': perm_means,
                   'permutation_mean': float(np.mean(perm_means)) if perm_means else None}


def permuted_labels(groups, y, role, repetitions=20):
    groups, y = np.asarray(groups), np.asarray(y)
    unique = sorted(set(groups))
    group_y = {}
    for g in unique:
        vals = set(y[groups == g])
        if role == 'source' and len(vals) != 1:
            raise ValueError('source group inconsistent')
        if role == 'assertion' and vals != {-1, 1}:
            raise ValueError('assertion directions missing')
        if role == 'source': group_y[g] = next(iter(vals))
    rng = np.random.Generator(np.random.PCG64(20261111))
    result = []
    for _ in range(repetitions):
        if role == 'source':
            shuffled = rng.permutation([group_y[g] for g in unique])
            mapping = dict(zip(unique, shuffled))
            result.append(np.array([mapping[g] for g in groups]))
        elif role == 'assertion':
            swap = dict(zip(unique, rng.integers(0, 2, len(unique))))
            result.append(np.array([v * (-1 if swap[g] else 1) for g, v in zip(groups, y)]))
        else:
            raise ValueError('unknown role')
    return result
