# gpuDKI: constraint and spatial TV (docs figure)

`dki_options_figure(outDir[, smoke])` reproduces the figure and the numbers of the section "Black voxels in the
kurtosis maps" of `docs/supported_models/DKI.rst` on the public demo data (ds006181, downloaded to
`~/Downloads/ds006181` if absent). Run `dki_options_figure(tempname, true)` first (2 slices, a few minutes), then the
full slab (about 20 min on an L40S GPU). Not part of `run_tests`.
