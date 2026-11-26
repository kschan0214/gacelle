# askadam benchmarks (docs: "Parameter Space Transform" and "Learning Rate")

Scripts behind the per-model benchmarks in `docs/advanced/askadam_parameter_transform.rst` and
`docs/advanced/askadam_learning_rate.rst`. Each model class is fitted with askadam to the phantom of its
noise-propagation demo (`benchmark_models.m`); `make_bench_script.m` makes a copy of the demo that reads the benchmark
settings (`bench_fitting.m`) and saves the estimate (`bench_save.m`), so the benchmarks follow the demos.

```matlab
addpath(fullfile(gacelleDir, 'tests', 'validation', 'askadam_benchmark'));
run_benchmark('learningrate', '/path/out_lr_smoke', true, {'IVIM', 'DTI'});   % smoke test, a few minutes
run_benchmark('learningrate', '/path/out_lr');                                % 1512 fits, about 7 h on an L40S
analyse_learning_rate_study('/path/out_lr');      % lr_results.txt (tables, per-model choice), fig_lr_rel.png
run_benchmark('transform', '/path/out_tr');                                   % 168 fits
analyse_transform_study('/path/out_tr');          % bench_results.txt, fig_bench_nmae.png
```

Settings a study does not vary are the class defaults of the GACELLE version that runs it (e.g. the transform study of
the docs used `initialLearnRate` 1e-3, the default before the learning-rate study; the learning-rate study used the
per-model transforms). Results therefore change with the defaults; the docs state the versions. GPU needed; not part of
`run_tests`.
