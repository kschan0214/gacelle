"""Step 3: OSIPI algorithms on the benchmark voxel samples. Usage: fit_osipi.py <tag> <snr list or all> <nmax> [njobs]
Writes results/fits/osipi_<tag>.npz/.txt: per data set, tissue, algorithm, SNR: [N x 3] (f, D, Dstar in um2/ms) and time."""
import sys, os, time, warnings
import numpy as np
from scipy.io import loadmat
from bench_paths import RES, DATA as DATA_ROOT, osipi
OsipiBase, REPO = osipi()
warnings.filterwarnings('ignore')
tag, snrarg, nmax = sys.argv[1], sys.argv[2], int(float(sys.argv[3])); njobs = int(sys.argv[4]) if len(sys.argv) > 4 else 16
ALGS = {'TF_reference_IVIMfit': dict(thresholds=300), 'IAR_LU_biexp': {}, 'OGC_AmsterdamUMC_Bayesian_biexp': {}}
out = os.path.join(RES, 'fits'); os.makedirs(out, exist_ok=True); R = {}; log = []
for ds, tissues in [('dro', ['GM', 'WM', 'CSF']), ('generic', ['GM', 'WM'])]:
    X = loadmat(os.path.join(RES, 'data', ds + '_sample.mat')); b = X['b'].ravel().astype(float)
    snrs = X['snr'].ravel().astype(int) if snrarg == 'all' else [int(s) for s in snrarg.split(',')]
    for a, kw in ALGS.items():
        fit = OsipiBase(algorithm=a, bvalues=b, **kw)
        for t in tissues:
            for k in snrs:
                y = X['sig_%s_snr%d' % (t, k)][:nmax].astype(float); t0 = time.time(); r = fit.osipi_fit(y, njobs=njobs); tt = time.time() - t0
                P = np.stack([r['f'], 1e3 * r['D'], 1e3 * r['Dp']], -1); R['%s/%s/%s/snr%d' % (ds, t, a, k)] = P; R['%s/%s/%s/time_snr%d' % (ds, t, a, k)] = tt
                log.append('%-8s %-4s SNR %3d %-32s N %4d %6.1f s  median f %.4f D %.3f Dstar %.1f' % (ds, t, k, a, len(y), tt, *np.median(P, 0))); print(log[-1], flush=True)
np.savez(os.path.join(out, 'osipi_%s.npz' % tag), **R); open(os.path.join(out, 'osipi_%s.txt' % tag), 'w').write('\n'.join(log) + '\n')
