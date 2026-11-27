"""Step 3 (whole DRO volume): OSIPI algorithms on all brain voxels (tissue fraction sum > 0.5) per SNR.
Usage: fit_osipi_volume.py <tag> <snr list|all> [njobs]. Writes results/fits/volume_<tag>_osipi_snr<k>.npz
(maps f, D, Dstar [um2/ms] per algorithm, times) and log lines in results/fits/volume_<tag>_osipi.txt."""
import sys, os, time, json, warnings
import numpy as np
from bench_paths import RES, DATA as DATA_ROOT, osipi
OsipiBase, REPO = osipi()
warnings.filterwarnings('ignore')
P = os.path.join(RES, 'data'); F = os.path.join(RES, 'fits'); os.makedirs(F, exist_ok=True)
tag = sys.argv[1]; njobs = int(sys.argv[3]) if len(sys.argv) > 3 else 16
snrs = json.load(open(os.path.join(P, 'dro_sample.json')))['snr'] if sys.argv[2] == 'all' else [int(s) for s in sys.argv[2].split(',')]
b = np.loadtxt(os.path.join(DATA_ROOT, 'Phantoms', 'brain', 'ground_truth', 'diffusive.bval'))
mask = np.load(os.path.join(P, 'dro_fraction.npy')).sum(-1) > 0.5; lab = np.argmax(np.load(os.path.join(P, 'dro_fraction.npy')), -1) + 1
ALGS = {'TF_reference_IVIMfit': dict(thresholds=300), 'IAR_LU_biexp': {}, 'OGC_AmsterdamUMC_Bayesian_biexp': {}}
for k in snrs:
    y = np.load(os.path.join(P, 'dro_snr%d.npy' % k)).astype(float)[mask]; R = {}
    for a, kw in ALGS.items():
        t0 = time.time(); r = OsipiBase(algorithm=a, bvalues=b, **kw).osipi_fit(y, njobs=njobs); tt = time.time() - t0
        for p, s in [('f', 1), ('D', 1e3), ('Dp', 1e3)]:
            m = np.zeros(mask.shape, np.float32); m[mask] = s * r[p]; R['%s/%s' % (a, 'Dstar' if p == 'Dp' else p)] = m
        R['%s/time' % a] = tt; gm = lab[mask] == 1
        l = 'SNR %3d %-32s %7.1f s (%d jobs)  GM median f %.4f D %.3f Dstar %.1f' % (k, a, tt, njobs, np.median(r['f'][gm]), 1e3 * np.median(r['D'][gm]), 1e3 * np.median(r['Dp'][gm]))
        print(l, flush=True); open(os.path.join(F, 'volume_%s_osipi.txt' % tag), 'a').write(l + '\n')
    np.savez_compressed(os.path.join(F, 'volume_%s_osipi_snr%d.npz' % (tag, k)), **R)
