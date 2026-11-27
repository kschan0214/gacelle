"""Step 2: brain DRO (diffusive regime) at several SNRs, same code as OSIPI phantoms/brain/sim_brain_phantom.py
(commit b339427) with a fixed seed, plus tissue-fraction maps (one-hot labels resampled the same way) and the voxel
sample used by the benchmark. Also the OSIPI CI data set (generic_brain.json, GenerateData, Gaussian noise).
Outputs: results/data/ (npy + mat)."""
import os, sys, json
import numpy as np, nibabel as nib
from scipy.ndimage import zoom
from scipy.io import savemat
from bench_paths import RES, DATA as DATA_ROOT, osipi
_, REPO = osipi()
from utilities.data_simulation.GenerateData import GenerateData
DATA = os.path.join(DATA_ROOT, 'Phantoms', 'brain')
OUT = os.path.join(RES, 'data'); os.makedirs(OUT, exist_ok=True)
SNRS = [10, 20, 50, 100, 200]; NSAMPLE = 2000; TISSUE = ['GM', 'WM', 'CSF']

nii = nib.load(os.path.join(DATA, 'ground_truth', 'hrgt_icbm_2009a_nls_3t.nii.gz'))
seg = np.squeeze(nii.get_fdata()[..., -1])
gt = json.load(open(os.path.join(DATA, 'ground_truth', 'diffusive_groundtruth.json')))
b = np.loadtxt(os.path.join(DATA, 'ground_truth', 'diffusive.bval'))
S0 = 1; fac = np.diag(nii.affine)[:3] / np.array([3, 3, 3])
S = np.zeros(list(seg.shape) + [b.size])
for i, (D, f, Ds) in enumerate(zip(gt['D'], gt['f'], gt['Dstar'])):
    S[seg == i + 1, :] = S0 * ((1 - f) * np.exp(-b * D) + f * np.exp(-b * Ds))
im = zoom(S, np.append(fac, 1), order=1)                                   # as sim_brain_phantom.py
frac = np.stack([zoom((seg == i + 1).astype(float), fac, order=1) for i in range(3)], -1)
sz = im.shape; rng = np.random.default_rng(2026)
np.save(os.path.join(OUT, 'dro_noiseless.npy'), im.astype(np.float32)); np.save(os.path.join(OUT, 'dro_fraction.npy'), frac.astype(np.float32))
noisy = {}
for snr in SNRS:
    n = rng.standard_normal(sz) + 1j * rng.standard_normal(sz)
    noisy[snr] = np.abs(im + S0 / snr * n).astype(np.float32)
    np.save(os.path.join(OUT, 'dro_snr%d.npy' % snr), noisy[snr])
# OSIPI's own SNR-200 realisation, for reference
osipi200 = np.asarray(nib.load(os.path.join(DATA, 'data', 'diffusive_snr200.nii.gz')).dataobj, np.float32)
print('DRO size', sz, 'OSIPI file', osipi200.shape, 'max |noiseless - OSIPI200| / (1/200):', np.max(np.abs(im - osipi200)) * 200)
# voxel sample: pure voxels (fraction >= 0.99) per tissue
idx = {}
for i, t in enumerate(TISSUE):
    v = np.flatnonzero(frac[..., i].ravel() >= 0.99); idx[t] = np.sort(rng.choice(v, min(NSAMPLE, v.size), replace=False))
    print(t, 'pure voxels', v.size, 'sampled', idx[t].size)
truth = {t: dict(D=gt['D'][i], f=gt['f'][i], Dstar=gt['Dstar'][i]) for i, t in enumerate(TISSUE)}
M = dict(b=b, snr=np.array(SNRS), tissue=np.array(TISSUE, dtype=object), truth_D=np.array(gt['D']), truth_f=np.array(gt['f']), truth_Dstar=np.array(gt['Dstar']))
for t in TISSUE:
    M['idx_' + t] = idx[t] + 1                                                # 1-based linear index (C order of the npy volume)
    for snr in SNRS: M['sig_%s_snr%d' % (t, snr)] = noisy[snr].reshape(-1, b.size)[idx[t]]
    M['sig_%s_noiseless' % t] = im.reshape(-1, b.size)[idx[t]]
savemat(os.path.join(OUT, 'dro_sample.mat'), M); json.dump(dict(truth=truth, snr=SNRS, nsample=NSAMPLE, seed=2026, size=list(sz)), open(os.path.join(OUT, 'dro_sample.json'), 'w'), indent=1)
# OSIPI CI protocol: generic_brain.json, GenerateData (Gaussian), 300 series per SNR, seed 42 as test_ivim_synthetic.py
cfg = json.load(open(os.path.join(REPO, 'tests/IVIMmodels/unit_tests/generic_brain.json'))); bg = np.array(cfg['config']['bvalues'], float)
G = dict(b=bg, snr=np.array([10, 30, 50, 100, 200]))
for t, key in [('GM', 'Gray matter'), ('WM', 'White matter')]:
    v = cfg[key]; G['truth_%s' % t] = np.array([v['D'], v['f'], v['Dp']])
    for snr in G['snr']:
        gd = GenerateData(rng=np.random.RandomState(42))
        G['sig_%s_snr%d' % (t, snr)] = np.array([gd.ivim_signal(v['D'], v['Dp'], v['f'], 1, bg, snr, False) for _ in range(300)])
savemat(os.path.join(OUT, 'generic_sample.mat'), G); print('generic: b', bg.size, 'series', G['sig_GM_snr10'].shape)
