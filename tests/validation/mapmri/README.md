# gpuMAPMRI: options and DIPY comparison (docs figure)

`mapmri_options_figure(outDir[, dipyFile])` fits every gpuMAPMRI option on one slice of the public demo data
(ds006181, Delta 13 ms; downloaded to `~/Downloads/ds006181` if absent) and makes the figure and table of the
"Positivity" section of `docs/supported_models/MAPMRI.rst`. For the DIPY reference column:

```bash
python dipy_mapmri_slice.py <outDir>/mapmri_slice_data.mat <outDir>/dipy_slice.mat   # dipy 1.8.0, cvxpy; ~25 min
```

then `mapmri_options_figure(outDir, fullfile(outDir, 'dipy_slice.mat'))`. GPU needed; not part of `run_tests`.
