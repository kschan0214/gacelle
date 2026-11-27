function fit_generic(methods, iterMC, iterBayes, tag)
%FIT_GENERIC step 3, OSIPI CI series (generic_brain.json; GM, WM x SNR 10..200 x 300 series, Gaussian noise):
% all 3000 series pooled in one call per method (voxels independent; for mcmc_bayes each tissue x SNR is its own label
% group of the hierarchical prior, no spatial prior). Writes results/fits/generic_<tag>_<method>.mat with
% est.(GM|WM).snr<k> = [300 x 3] (f, D, Dstar [um2/ms]), time, R-hat.
P = bench_paths(); root = P.work; if ~exist(fullfile(root, 'results', 'fits'), 'dir'); mkdir(fullfile(root, 'results', 'fits')); end
X = load(fullfile(root, 'results', 'data', 'generic_sample.mat')); b = double(X.b(:)) / 1e3; snr = double(X.snr(:))';
Y = []; L = []; key = {};
for t = {'GM', 'WM'}; for k = snr; Y = [Y; double(X.(sprintf('sig_%s_snr%d', t{1}, k)))]; L = [L; (numel(key) + 1) * ones(300, 1)]; key{end+1} = {t{1}, k}; end; end %#ok<AGROW>
N = size(Y, 1); data = reshape(Y, [N 1 1 numel(b)]); mask = true(N, 1);
MC = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', iterMC, 'burnin', 0.5, 'thinning', max(1, round(iterMC / 500)), 'repetition', 4, ...
            'overdisp', 0.01, 'parameterTransform', 'sigmoid', 'adaptStepSize', true, 'adaptCovariance', true, 'bThreshold', 0.3, 'metric', {{'median', 'mean', 'std'}}, ...
            'lb', [0 0 0 0 0.001]);   % D* >= 0: the benchmark ran before the MCMC default D* >= 3 (mcmc_lb3 sets it)
BH = MC; BH.iteration = iterBayes; BH.thinning = max(1, round(iterBayes / 500)); BH.mcmcClass = 'mcmc_bayes'; BH.likelihood = 'marginal_S0noise'; BH.S0Param = 'S0';
BH.prior.hierarchical = struct('params', {{'f', 'D'}}); BH.autoMemManage = 0;
fid = fopen(fullfile(root, 'results', 'fits', ['generic_' tag '.txt']), 'a');
for m = methods
    switch m{1}
        case 'askadam';    f = struct('solver', 'askadam', 'bThreshold', 0.3); E = [];
        case 'askadam_lr1e2'; f = struct('solver', 'askadam', 'bThreshold', 0.3, 'initialLearnRate', 1e-2, 'decayRate', 0); E = [];
        case 'mcmc';       f = MC; E = [];
        case 'bayes_hier'; f = BH; E = struct('priorLabels', L);
    end
    rng(1); gpurng(1); t0 = tic; [~, o] = evalc('gpuIVIM(b).estimate(data, mask, E, f)'); tt = toc(t0);
    if startsWith(m{1}, 'askadam'); P = o.final; rh = []; else; P = o.median; rh = o.diagnostics.rhat; end
    S = struct('method', m{1}, 'time', tt, 'fitting', f, 'labels', L); S.key = key; S.rhat = rh;
    for g = 1:numel(key)
        i = L == g; S.est.(key{g}{1}).(sprintf('snr%d', key{g}{2})) = [P.f(i) P.D(i) P.Dstar(i)];
    end
    if isfield(o, 'hyper'); S.hyper = o.hyper; end
    save(fullfile(root, 'results', 'fits', sprintf('generic_%s_%s.mat', tag, m{1})), '-struct', 'S');
    r = NaN; if ~isempty(rh); r = max(cellfun(@(p) median(rh.(p)(:), 'omitnan'), {'f', 'D', 'Dstar'})); end
    l = sprintf('%-10s N %d  %7.1f s  median R-hat %.3f', m{1}, N, tt, r); disp(l); fprintf(fid, '%s\n', l);
end
fclose(fid);
end
