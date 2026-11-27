function run_benchmark(mode)
%RUN_BENCHMARK GACELLE fits of the IVIM / OSIPI brain-phantom benchmark (docs: supported models, IVIM).
%   Run make_dro.py and dro_to_mat.py first (see README.md). mode = 'full' (as in the docs; about 12 h of GPU time on one
%   GPU) or 'smoke' (SNR 50, short chains, a few minutes; tag 'smoke'). Outputs: <IVIM_BENCH_WORK>/results/fits.
if nargin < 1; mode = 'smoke'; end
P = bench_paths(); %#ok<NASGU>
switch mode
    case 'smoke'
        fit_volume(50, {'askadam', 'askadam_tv', 'mcmc', 'mcmc_lb3', 'bayes_hier', 'bayes_mrf'}, 2e3, 'smoke');
        fit_generic({'askadam', 'mcmc', 'bayes_hier'}, 1e3, 1e3, 'smoke');
    case 'full'
        fit_volume([10 20 50 100 200], {'askadam', 'askadam_lr1e2', 'askadam_tv', 'mcmc', 'mcmc_rician'}, 1e5, 'full');
        fit_volume([10 50 200], {'mcmc_lb3', 'askadam_lb3', 'askadam_linear', 'askadam_sine'}, 1e5, 'full');
        fit_volume([10 20 50], {'bayes_hier', 'bayes_mrf'}, 5e4, 'full');
        fit_generic({'askadam', 'askadam_lr1e2', 'mcmc', 'bayes_hier'}, 1e5, 5e4, 'full');
    otherwise
        error('run_benchmark: mode must be ''smoke'' or ''full''');
end
end
