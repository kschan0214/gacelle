# DIPY MapmriModel (radial order 6, Laplacian GCV) without and with the positivity constraint on the slice written by
# mapmri_options_figure.m:  python dipy_mapmri_slice.py <outDir>/mapmri_slice_data.mat <outDir>/dipy_slice.mat
# Tested with dipy 1.8.0, numpy 1.26, cvxpy 1.5 (positivity). Indices in DIPY units (mm).
import sys, time, warnings, numpy as np, scipy.io as sio
from dipy.core.gradients import gradient_table
from dipy.reconst import mapmri
warnings.filterwarnings('ignore')
src, out = sys.argv[1], sys.argv[2]
L = sio.loadmat(src, squeeze_me=True)
b = L['bvals'].astype(float); g = L['bvecs'].astype(float).T
gt = gradient_table(b, g, big_delta=float(L['Delta'])*1e-3, small_delta=float(L['delta'])*1e-3, b0_threshold=10)
y = L['y'].astype(float).reshape(L['y'].shape[0], L['y'].shape[1], len(b)); mask = L['mask'].astype(bool)
res = {}
for nm, pos in [('ls', False), ('pos', True)]:
    model = mapmri.MapmriModel(gt, radial_order=6, laplacian_regularization=True, laplacian_weighting='GCV', positivity_constraint=pos, pos_grid=15, pos_radius='adaptive')
    t0 = time.time(); f = model.fit(y, mask=mask); tt = time.time() - t0
    res[nm] = {'RTOP': f.rtop(), 'RTAP': f.rtap(), 'RTPP': f.rtpp(), 'MSD': f.msd(), 'NG': f.ng(), 'tt': tt}
    print(f'DIPY {nm}: {tt:.1f} s for {mask.sum()} voxels', flush=True)
    sio.savemat(out, res)
