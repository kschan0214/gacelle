# gpuIVIM benchmark on the OSIPI brain phantom

Scripts behind the benchmark and the solver guidance on the IVIM page of the documentation
(`docs/supported_models/IVIM.rst`). They compare GACELLE (askadam, askadam with TV, MCMC, mcmc_bayes) with three fits of
the OSIPI Task Force 2.4 IVIM code collection on the OSIPI brain digital reference object (DRO), and on OSIPI's in vivo
brain data. No data or results are stored here.

## Requirements
- MATLAB with a GPU, GACELLE (this repository).
- Python 3.11 with numpy, scipy, dipy, joblib, nibabel, statsmodels, tqdm, matplotlib, h5py
  (versions used: numpy 2.4.6, scipy 1.17.1, dipy 1.12.1, joblib 1.6.0, nibabel 5.4.2).
- A clone of https://github.com/OSIPI/TF2.4_IVIM-MRI_CodeCollection (the docs used commit b339427).
- The OSIPI TF2.4 data, Zenodo record 22959607 (CC-BY 4.0, ~260 MB zip): downloaded by
  `utils/check_ivim_invivo_demo_data.m` (called by `bench_paths.m`) if absent.

## Folders (environment variables)
| Variable | Meaning | Default |
|---|---|---|
| `IVIM_BENCH_WORK` | results root; outputs in `<work>/results` | `<tempdir>/gacelle_ivim_osipi` |
| `IVIM_BENCH_DATA` | OSIPI data (unzipped Zenodo record) | `~/Downloads/OSIPI_TF24_zenodo22959607` |
| `OSIPI_REPO` | OSIPI code collection clone (Python scripts) | required |

Run the Python scripts from this folder without `-I` (they import `bench_paths.py`).

## Steps
| Step | Command | What |
|---|---|---|
| 1 | `python smoke_osipi.py` | OSIPI fits on noiseless GM/WM signals must return the truth; time per voxel |
| 2 | `python make_dro.py` | brain DRO (OSIPI `sim_brain_phantom.py`, diffusive regime, seed 2026) at SNR 10/20/50/100/200, tissue fractions, 2000 pure voxels per tissue; OSIPI CI series (`generic_brain.json`, Gaussian noise, 300 per SNR) |
| 2 | `python dro_to_mat.py` | volumes, mask (tissue fraction > 0.5), labels for MATLAB |
| 3 | `python fit_osipi_volume.py full all 16` | OSIPI `TF_reference_IVIMfit` (threshold 300), `IAR_LU_biexp`, `OGC_AmsterdamUMC_Bayesian_biexp`, whole DRO, 16 CPU workers |
| 3 | `python fit_osipi.py full all 100000 16` | the same on the voxel samples and the CI series |
| 3 | `matlab -batch "run_benchmark('full')"` | GACELLE fits (`fit_volume.m`, `fit_generic.m`); `'smoke'` for a short check |
| 4 | `python analyze.py full final` (`... full docs docs`) | metrics (median relative error, relative IQR, relative RMSE, time) and figures; `docs` = the subset in the documentation |
| 5 | `matlab -batch "addpath('../model_figures'); model_figure('IVIM', '<work>/results/invivo'); export_invivo_maps"`, then `python invivo_osipi.py` | in vivo figure (docs) and OSIPI fits on the same slab, side by side |

askadam diagnostics behind the "Choosing a solver" section (MATLAB, after step 2): `askadam_check.m` (start, stopping,
learning rate, bounds, loss, transform on 2000 GM voxels), `askadam_check_volume.m` (whole volume, Adam epsilon scaling),
`askadam_lr_scan.m`, `askadam_tv_scan.m`, `plot_askadam_check.m`, `plot_tv.m`; in vivo: `invivo_mcmc_check.m` (f-D*
posterior ridge), `invivo_mcmc_lb3.m`, `invivo_askadam_lb3.m`, `invivo_askadam_transform.m`; `mcmc_timing.m` (MCMC time
vs number of voxels).

## Notes
- The benchmark MCMC fits ran before gpuIVIM's MCMC default `D* >= 3` um2/ms; the scripts set the bound explicitly
  (`mcmc`: 0, `mcmc_lb3`: 3) to reproduce them.
- `mcmc_bayes` fits use `autoMemManage = 0`: the volume fits one GPU; the memory probe ran a short two-stage MRF fit on
  non-brain voxels that gave a non-positive-definite stage-1 covariance.
- The DRO has one parameter set per tissue, which favours population and spatial priors and TV.
- Fit times in the docs were measured on a shared GPU and are indicative.
