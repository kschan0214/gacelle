"""Step 4: metrics and figures. Usage: analyze.py <gacelle volume tag> <out tag>
DRO: whole-volume fits evaluated on the sampled pure voxels (results/data/dro_sample.*); generic: OSIPI CI series.
Metrics per method x tissue x SNR x parameter: median relative bias, relative IQR, relative RMSE, plus fit time per
volume. Writes results/analysis_<out>/ (csv, txt, png)."""
import os, sys, glob, json, numpy as np, h5py, csv
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from scipy.io import loadmat
from bench_paths import RES as R
P = os.path.join(R, 'data'); F = os.path.join(R, 'fits')
vtag, otag = sys.argv[1], sys.argv[2]; OUT = os.path.join(R, 'analysis_' + otag); os.makedirs(OUT, exist_ok=True)
S = loadmat(os.path.join(P, 'dro_sample.mat')); J = json.load(open(os.path.join(P, 'dro_sample.json'))); SNRS = J['snr']
TRUTH = {'GM': (0.044, 0.81, 84.), 'WM': (0.033, 0.86, 76.), 'CSF': (0.0, 3.0, np.nan)}; PAR = ['f', 'D', 'Dstar']
DOCS = len(sys.argv) > 3 and sys.argv[3] == 'docs'
IDX = {t: S['idx_' + t].ravel() - 1 for t in ['GM', 'WM', 'CSF']}       # C-order linear index into the volume
OSIPI = ['TF_reference_IVIMfit', 'IAR_LU_biexp', 'OGC_AmsterdamUMC_Bayesian_biexp']; GAC = ['askadam', 'askadam_linear', 'askadam_sine', 'askadam_lb3', 'askadam_lr1e2', 'askadam_tv', 'mcmc', 'mcmc_lb3', 'mcmc_rician', 'bayes_hier', 'bayes_mrf']
SRC = {}   # optional (file method, tag) per method; default (method, vtag)
LABEL = {'askadam': 'GACELLE askadam', 'askadam_lr1e2': 'GACELLE askadam (lr 1e-2, no decay)', 'askadam_tv': 'GACELLE askadam + 3D TV (f, D)', 'askadam_lb3': 'GACELLE askadam, D* >= 3', 'askadam_linear': 'GACELLE askadam, linear', 'askadam_sine': 'GACELLE askadam, sine', 'mcmc_rician': 'GACELLE MCMC, Rician lik.', 'mcmc_lb3': 'GACELLE MCMC, D* >= 3', 'mcmc': 'GACELLE MCMC (median)', 'bayes_hier': 'GACELLE Bayes (hier.)', 'bayes_mrf': 'GACELLE Bayes (hier.+MRF)',
         'TF_reference_IVIMfit': 'OSIPI TF_reference (consensus)', 'IAR_LU_biexp': 'OSIPI IAR_LU_biexp', 'OGC_AmsterdamUMC_Bayesian_biexp': 'OSIPI OGC Bayesian'}
if DOCS:   # subset of methods for the documentation figures
    GAC = ['askadam', 'askadam_tv', 'mcmc_lb3', 'bayes_hier', 'bayes_mrf']
    LABEL.update({'mcmc_lb3': 'GACELLE MCMC (D* >= 3, median)', 'bayes_hier': 'GACELLE Bayes (hier. f, D)', 'bayes_mrf': 'GACELLE Bayes (hier. + MRF)'})
def load_gac(m, k):
    fm, tg = SRC.get(m, (m, vtag)); fn = os.path.join(F, 'volume_%s_%s_snr%d.mat' % (tg, fm, k))
    if not os.path.exists(fn): return None
    with h5py.File(fn, 'r') as h: return {p: np.array(h['est'][p]).T for p in PAR}, float(np.array(h['time']).ravel()[0])
def load_osi(a, k):
    fn = os.path.join(F, 'volume_%s_osipi_snr%d.npz' % (vtag, k))
    if not os.path.exists(fn): return None
    z = np.load(fn); return {p: z['%s/%s' % (a, p)] for p in PAR}, float(z['%s/time' % a])
rows = []; maps = {}
for k in SNRS:
    for m in GAC + OSIPI:
        r = load_gac(m, k) if m in GAC else load_osi(m, k)
        if r is None: continue
        est, tt = r; maps[(m, k)] = est
        for t in ['GM', 'WM', 'CSF']:
            for j, p in enumerate(PAR):
                tr = TRUTH[t][j]
                if np.isnan(tr) or (p == 'f' and tr == 0): 
                    v = est[p].ravel()[IDX[t]]; rows.append(dict(set='DRO', method=m, tissue=t, snr=k, param=p, truth=tr, median=np.median(v), bias=np.nan, iqr=np.nan, rmse=np.nan, abs_bias=np.median(v) - (0 if np.isnan(tr) else tr), time=tt)); continue
                v = est[p].ravel()[IDX[t]]; e = (v - tr) / tr
                rows.append(dict(set='DRO', method=m, tissue=t, snr=k, param=p, truth=tr, median=np.median(v), bias=np.median(e), iqr=np.subtract(*np.percentile(e, [75, 25])), rmse=np.sqrt(np.mean(e ** 2)), abs_bias=np.median(v) - tr, time=tt))
# generic series
G = loadmat(os.path.join(P, 'generic_sample.mat')); GS = G['snr'].ravel().astype(int)
gt = {t: (G['truth_' + t].ravel()[1], 1e3 * G['truth_' + t].ravel()[0], 1e3 * G['truth_' + t].ravel()[2]) for t in ['GM', 'WM']}   # f, D, Dstar
osf = os.path.join(F, 'osipi_%s.npz' % vtag); O = np.load(osf) if os.path.exists(osf) else None
for m in ['askadam', 'askadam_lr1e2', 'mcmc', 'bayes_hier'] + OSIPI:
    for t in ['GM', 'WM']:
        for k in GS:
            if m in OSIPI:
                if O is None or 'generic/%s/%s/snr%d' % (t, m, k) not in O.files: continue
                est = O['generic/%s/%s/snr%d' % (t, m, k)]; tt = float(O['generic/%s/%s/time_snr%d' % (t, m, k)])
            else:
                fm, tg = SRC.get(m, (m, vtag)); fn = os.path.join(F, 'generic_%s_%s.mat' % (tg, fm))
                if not os.path.exists(fn): continue
                X = loadmat(fn, simplify_cells=True)
                if 'snr%d' % k not in X['est'][t]: continue
                est = X['est'][t]['snr%d' % k]; tt = float(X['time'])
            for j, p in enumerate(PAR):
                tr = gt[t][j]; e = (est[:, j] - tr) / tr
                rows.append(dict(set='generic', method=m, tissue=t, snr=int(k), param=p, truth=tr, median=np.median(est[:, j]), bias=np.median(e), iqr=np.subtract(*np.percentile(e, [75, 25])), rmse=np.sqrt(np.mean(e ** 2)), abs_bias=np.median(est[:, j]) - tr, time=tt))
with open(os.path.join(OUT, 'metrics.csv'), 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# text table: relative median bias / IQR (%) per method at each SNR, GM and WM
L = []
for st in ['DRO', 'generic']:
    for t in ['GM', 'WM']:
        L.append('\n== %s %s: median relative error / relative IQR (%%), RMSE (%%)' % (st, t))
        for p in PAR:
            L.append('  %s' % p)
            for m in GAC + OSIPI:
                rr = [r for r in rows if r['set'] == st and r['tissue'] == t and r['param'] == p and r['method'] == m]
                if rr: L.append('    %-34s ' % LABEL[m] + '  '.join('SNR%-3d %+6.0f/%4.0f %5.0f' % (r['snr'], 100 * r['bias'], 100 * r['iqr'], 100 * r['rmse']) for r in sorted(rr, key=lambda r: r['snr'])))
L.append('\n== DRO CSF (truth f 0, D 3.0): median f, D')
for m in GAC + OSIPI:
    rr = [r for r in rows if r['set'] == 'DRO' and r['tissue'] == 'CSF' and r['method'] == m]
    if rr: L.append('    %-34s ' % LABEL[m] + '  '.join('SNR%-3d f %.3f D %.2f' % (k, [r['median'] for r in rr if r['snr'] == k and r['param'] == 'f'][0], [r['median'] for r in rr if r['snr'] == k and r['param'] == 'D'][0]) for k in sorted({r['snr'] for r in rr})))
L.append('\n== time per whole DRO volume (67102 voxels), s')
for m in GAC + OSIPI:
    tt = {r['snr']: r['time'] for r in rows if r['set'] == 'DRO' and r['method'] == m}
    if tt: L.append('    %-34s ' % LABEL[m] + '  '.join('SNR%-3d %7.1f' % (k, tt[k]) for k in sorted(tt)))
open(os.path.join(OUT, 'metrics.txt'), 'w').write('\n'.join(L) + '\n'); print('\n'.join(L))
# figure 1: bias and RMSE vs SNR (DRO and generic; GM, WM)
for st in (['DRO'] if DOCS else ['DRO', 'generic']):
    fig, ax = plt.subplots(4, 3, figsize=(14, 13), sharex=True)
    for i, (t, q) in enumerate([(t, q) for t in ['GM', 'WM'] for q in ['bias', 'rmse']]):
        for j, p in enumerate(PAR):
            a = ax[i, j]
            for m in GAC + OSIPI:
                rr = sorted([r for r in rows if r['set'] == st and r['tissue'] == t and r['param'] == p and r['method'] == m], key=lambda r: r['snr'])
                if rr: a.plot([r['snr'] for r in rr], [100 * r[q] for r in rr], 'o-' if m in GAC else 's--', label=LABEL[m], ms=4)
            a.set_xscale('log'); a.axhline(0, color='k', lw=0.5); a.set_title('%s %s, %s (%%)' % (t, p, 'median rel. error' if q == 'bias' else 'rel. RMSE'), fontsize=9)
            if i == 3: a.set_xlabel('SNR (b = 0)')
    ax[0, 0].legend(fontsize=7); fig.suptitle('%s: accuracy and precision vs SNR' % ('Brain DRO (Rician)' if st == 'DRO' else 'OSIPI generic_brain series (Gaussian)')); fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'snr_%s.png' % st), dpi=80); plt.close(fig)
# figure 2: maps (axial slice) at SNR 20 and 200, f / D / D* per method, with the ground truth
fr = np.load(os.path.join(P, 'dro_fraction.npy')); z = fr.shape[2] // 2 + 4; mask = fr.sum(-1) > 0.5
gtm = {p: sum(fr[..., i] * TRUTH[t][j] if not np.isnan(TRUTH[t][j]) else 0 * fr[..., i] for i, t in enumerate(['GM', 'WM', 'CSF'])) for j, p in enumerate(PAR)}
for k in ([50] if DOCS else [10, 20, 200]):
    ms = [m for m in GAC + OSIPI if (m, k) in maps]
    if not ms: continue
    fig, ax = plt.subplots(3, len(ms) + 1, figsize=(2.3 * (len(ms) + 1), 7.5))
    for j, (p, cl) in enumerate([('f', (0, 0.15)), ('D', (0, 3.5)), ('Dstar', (0, 100))]):
        for c, (nm, im) in enumerate([('ground truth', gtm[p])] + [(LABEL[m], maps[(m, k)][p]) for m in ms]):
            a = ax[j, c]; a.imshow(np.rot90(np.where(mask[:, :, z], im[:, :, z], 0)), cmap='gray', vmin=cl[0], vmax=cl[1]); a.axis('off')
            if j == 0: a.set_title(nm.replace(' (', '\n('), fontsize=7)
        ax[j, 0].text(-0.15, 0.5, p, transform=ax[j, 0].transAxes, rotation=90, va='center', fontweight='bold')
    fig.suptitle('Brain DRO, SNR %d (f 0-0.15, D 0-3.5, D* 0-100 µm²/ms)' % k); fig.tight_layout(); fig.savefig(os.path.join(OUT, 'maps_snr%d.png' % k), dpi=80); plt.close(fig)
print('written', OUT)
