# Model page figures (docs: "In vivo example" sections)

`model_figure(model, outDir[, smoke])` fits a model to a few slices of the public demo data with askadam, MCMC
(adaptive Metropolis-Hastings, 2 chains of 1e4 iterations) and the model's main option, and writes the figure, the
maps (.mat) and a table of medians, fit times and R-hat (.txt). `plot_model_figure` redraws a figure from the .mat.
Data: ds006181 (diffusion) and zenodo 22666992 (GRE), downloaded to `~/Downloads` if absent
(`load_dwi_demo.m`, `load_gre_demo.m`).

```matlab
addpath(fullfile(gacelleDir, 'tests', 'validation', 'model_figures'));
model_figure('NODDI', tempname, true);     % smoke test, 1 slice, a minute
model_figure('NODDI', '/path/out');         % 3 slices, a few minutes (MCRMWI about 3 min of MCMC)
```

Models: R2star, JointR1R2star, GREMWI, MCRMWI, PDF, mcTFI, DTI, NODDI, SANDI, NEXI, AxCaliberSMT, mcmicro. GPU needed; not
part of `run_tests`. These are short demonstrations, not converged reference results.
