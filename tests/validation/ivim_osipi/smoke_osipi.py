"""Step 1 smoke test: OSIPI algorithms on noiseless brain signals (must return the truth) and timing on 10 noisy voxels."""
import sys, os, time, json, warnings
import numpy as np
from bench_paths import RES, DATA as DATA_ROOT, osipi
OsipiBase, REPO = osipi()
warnings.filterwarnings('ignore')
cfg = json.load(open(os.path.join(REPO, 'tests/IVIMmodels/unit_tests/generic_brain.json')))
b = np.array(cfg['config']['bvalues'], float)
truth = {k: cfg[k] for k in ['Gray matter', 'White matter']}
sig = lambda D, f, Dp: (1 - f) * np.exp(-b * D) + f * np.exp(-b * Dp)
algs = {'TF_reference_IVIMfit': dict(thresholds=300), 'IAR_LU_biexp': {}, 'OGC_AmsterdamUMC_Bayesian_biexp': {}}
out = os.path.join(RES, 'smoke'); os.makedirs(out, exist_ok=True); rng = np.random.default_rng(1); lines = []
for a, kw in algs.items():
    fit = OsipiBase(algorithm=a, bvalues=b, **kw)
    for t, v in truth.items():
        r = fit.osipi_fit(sig(v['D'], v['f'], v['Dp'])[None, :])
        lines.append('%-34s %-13s noiseless: f %.4f (%.4f)  D %.3e (%.3e)  Dp %.4f (%.4f)' % (a, t, r['f'][0], v['f'], r['D'][0], v['D'], r['Dp'][0], v['Dp']))
    v = truth['Gray matter']; s = sig(v['D'], v['f'], v['Dp']); y = np.abs(s + 0.02 * (rng.standard_normal((10, b.size)) + 1j * rng.standard_normal((10, b.size))))
    t0 = time.time(); r = fit.osipi_fit(y); dt = (time.time() - t0) / 10
    lines.append('%-34s 10 noisy GM voxels (SNR 50): %.1f ms/voxel; median f %.4f D %.3e Dp %.4f' % (a, 1e3 * dt, np.median(r['f']), np.median(r['D']), np.median(r['Dp'])))
open(os.path.join(out, 'smoke_osipi.txt'), 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
