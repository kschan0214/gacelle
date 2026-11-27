"""OSIPI algorithms on the in vivo brain data (same 3 slices and trace-weighted signal as model_figure('IVIM')), and a
figure with the GACELLE fits (results/invivo/IVIM_figure.mat). Writes results/invivo/invivo_osipi.npz/.txt/.png."""
import os, sys, numpy as np, nibabel as nib, warnings
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.io import loadmat
from bench_paths import RES, DATA as DATA_ROOT, osipi
OsipiBase, REPO = osipi()
warnings.filterwarnings('ignore')
P = os.path.join(DATA_ROOT, 'Data', 'brain')
O = sys.argv[1] if len(sys.argv) > 1 else os.path.join(RES, 'invivo'); os.makedirs(O, exist_ok=True)   # folder of model_figure('IVIM') + export_invivo_maps
dwi = np.asarray(nib.load(os.path.join(P, 'brain.nii.gz')).dataobj, float); bval = np.loadtxt(os.path.join(P, 'brain.bval'))
nz = dwi.shape[2]; zc = round(0.5 * nz); z = np.arange(zc - 1, zc + 2) - 1          # MATLAB zc-1:zc+1 (1-based) -> 0-based
b = np.unique(bval); y = np.stack([np.exp(np.mean(np.log(np.maximum(dwi[:, :, z][..., bval == v], 1)), -1)) for v in b], -1)
gm = np.asarray(nib.load(os.path.join(P, 'brain_mask_gray_matter.nii.gz')).dataobj)[:, :, z] > 0
wm = np.asarray(nib.load(os.path.join(P, 'brain_mask_white_matter.nii.gz')).dataobj)[:, :, z] > 0
mask = gm | wm; wm = wm & ~gm          # as load_ivim_demo.m: GM and WM masks of the data set
ALGS = {'TF_reference_IVIMfit': dict(thresholds=300), 'IAR_LU_biexp': {}, 'OGC_AmsterdamUMC_Bayesian_biexp': {}}
R = {}; L = []
for a, kw in ALGS.items():
    r = OsipiBase(algorithm=a, bvalues=b, **kw).osipi_fit(y[mask], njobs=16)
    for p, s, q in [('f', 1, 'f'), ('D', 1e3, 'D'), ('Dp', 1e3, 'Dstar')]:
        m = np.zeros(mask.shape); m[mask] = s * r[p]; R['%s/%s' % (a, q)] = m
    L.append('%-34s GM f %.3f D %.3f Dstar %5.1f | WM f %.3f D %.3f Dstar %5.1f' % (a, *[np.median(R['%s/%s' % (a, q)][t]) for t in (gm, wm) for q in ('f', 'D', 'Dstar')]))
np.savez_compressed(os.path.join(O, 'invivo_osipi.npz'), mask=mask, gm=gm, wm=wm, **R); open(os.path.join(O, 'invivo_osipi.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
G = loadmat(os.path.join(O, 'IVIM_figure_maps_v7.mat'), simplify_cells=True)   # exported from IVIM_figure.mat (v7.3)
gac = [(G[k]['label'], G[k]) for k in sorted(k for k in G if k.startswith('m'))]
for nm, mp in gac:   # GACELLE medians in the same GM / WM masks
    L.append('%-34s GM f %.3f D %.3f Dstar %5.1f | WM f %.3f D %.3f Dstar %5.1f' % (nm, *[np.median(mp[q][t]) for t in (gm, wm) for q in ('f', 'D', 'Dstar')]))
open(os.path.join(O, 'invivo_osipi.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L[-len(gac):]))
cols = gac + [(a, {q: R['%s/%s' % (a, q)] for q in ('f', 'D', 'Dstar')}) for a in ALGS]
fig, ax = plt.subplots(3, len(cols), figsize=(2.4 * len(cols), 7.6)); s = 1
for j, (p, cl) in enumerate([('f', (0, 0.3)), ('D', (0, 3)), ('Dstar', (0, 100))]):
    for c, (nm, mp) in enumerate(cols):
        a = ax[j, c]; a.imshow(np.rot90(np.where(mask[:, :, s], mp[p][:, :, s], 0)), cmap='gray', vmin=cl[0], vmax=cl[1]); a.axis('off')
        if j == 0: a.set_title(nm.replace(', ', ',\n').replace('_biexp', '\n_biexp'), fontsize=7)
    ax[j, 0].text(-0.12, 0.5, p, transform=ax[j, 0].transAxes, rotation=90, va='center', fontweight='bold')
fig.suptitle('OSIPI in vivo brain data (middle slice of 3, GM + WM): GACELLE (left) and OSIPI (right); f 0-0.3, D 0-3, D* 0-100 µm²/ms'); fig.tight_layout()
fig.savefig(os.path.join(O, 'invivo_gacelle_osipi.png'), dpi=80)
