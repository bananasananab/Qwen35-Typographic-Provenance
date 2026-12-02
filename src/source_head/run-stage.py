import importlib.util
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('fit_stage', here / 'fit-stage.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
if sys.argv[1] == 'input':
    module.input_registration()
elif sys.argv[1] == 'checks':
    import numpy as np
    from readout_fit import fit_path, predict, auc_count2
    labels = np.array([0] * 200 + [1] * 200)
    scores = np.r_[np.zeros(200), np.ones(200)]
    choice = module.threshold(scores, labels)
    assert choice['chosen']['tau'] == 0 and choice['chosen']['fp'] == choice['chosen']['fn'] == 0
    assert auc_count2(np.array([0., 1., 1., 2.]), np.array([0, 0, 1, 1])) == 7
    rng = np.random.default_rng(71)
    x = rng.normal(size=(20, 5)); x[:, 4] = 3
    y = rng.normal(size=20); lam = 0.1
    model = fit_path(x, y, [lam])[0]
    mean, scale, coef, intercept = model
    z = np.divide(x-mean, scale, out=np.zeros_like(x), where=scale != 0)
    gram_coef = np.linalg.solve(z.T @ z + len(x)*lam*np.eye(x.shape[1]), z.T @ (y-y.mean()))
    assert np.max(np.abs(coef-gram_coef)) < 1e-10
    altered = x.copy(); altered[:,4] += 100
    assert np.max(np.abs(predict(model,x) - predict(model,altered))) < 1e-12
    print('PASS threshold equality, exact AUROC ties, primal/SVD agreement, zero-scale prediction')
elif sys.argv[1] == 'fit':
    import json
    reg = json.loads((here / 'input-registration.json').read_text(encoding='utf-8'))
    if module.sha(here / 'input-registration.json') != (here / 'input-registration.sha256').read_text().strip():
        raise ValueError('registration lock mismatch')
    inventory = json.loads((module.WORK / 'cache-inventory-v01.json').read_text(encoding='utf-8'))
    rows = [json.loads(line) for line in (module.ROOT / inventory['row_map']['path']).read_text(encoding='utf-8').splitlines()]
    module.run_fit(rows, reg, inventory)
elif sys.argv[1] == 'predict':
    exec(compile((here / 'predict.py').read_bytes(), str(here / 'predict.py'), 'exec'), {'__file__':str(here / 'predict.py'), '__name__':'__main__'})
elif sys.argv[1] == 'statistics':
    exec(compile((here / 'statistics.py').read_bytes(), str(here / 'statistics.py'), 'exec'), {'__file__':str(here / 'statistics.py'), '__name__':'__main__'})
else:
    raise SystemExit('stage not yet implemented')
