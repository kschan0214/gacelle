"""DRO volumes (npy) -> results/data/dro_volumes.mat for MATLAB: y_snr<k> [x,y,z,Nb], mask (tissue fraction sum > 0.5),
labels (1 GM, 2 WM, 3 CSF; largest fraction), fraction [x,y,z,3], noiseless, b, sample indices (1-based, MATLAB order)."""
import os, json, numpy as np
from scipy.io import savemat, loadmat
from bench_paths import RES
P = os.path.join(RES, 'data')
fr = np.load(os.path.join(P, 'dro_fraction.npy')); sz = fr.shape[:3]
mask = fr.sum(-1) > 0.5; lab = (np.argmax(fr, -1) + 1) * mask
S = loadmat(os.path.join(P, 'dro_sample.mat'))
M = dict(mask=mask, labels=lab.astype(np.uint8), fraction=fr, noiseless=np.load(os.path.join(P, 'dro_noiseless.npy')), b=S['b'])
for k in json.load(open(os.path.join(P, 'dro_sample.json')))['snr']: M['y_snr%d' % k] = np.load(os.path.join(P, 'dro_snr%d.npy' % k))
for t in ['GM', 'WM', 'CSF']:   # C-order linear index (1-based) -> MATLAB (Fortran) linear index
    ijk = np.unravel_index(S['idx_' + t].ravel() - 1, sz); M['idx_' + t] = np.ravel_multi_index(ijk, sz, order='F') + 1
savemat(os.path.join(P, 'dro_volumes.mat'), M, do_compression=True)
print('size', sz, 'mask voxels', mask.sum(), 'labels', [(lab == i).sum() for i in (1, 2, 3)])
