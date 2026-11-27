function fit_volume(snrs, methods, iter, tag)
%FIT_VOLUME step 3 (whole DRO volume, 67102 brain voxels): gpuIVIM askadam, plain MCMC and mcmc_bayes
%   (hierarchical prior with tissue labels; hierarchical + MRF) per SNR.
%   fit_volume(50, {'askadam','mcmc','mcmc_rician','bayes_hier','bayes_mrf'}, 2e3, 'smoke')   smoke test
%   fit_volume([10 20 50 100 200], {...}, 1e5, 'full')
% Writes results/fits/volume_<tag>_<method>_snr<k>.mat (maps f, D, Dstar [um2/ms]; MCMC: median, mean, std, R-hat;
% time; settings) and a log line per fit in results/fits/volume_<tag>.txt.
P = bench_paths(); root = P.work;
V = load(fullfile(root, 'results', 'data', 'dro_volumes.mat')); b = double(V.b(:)) / 1e3; mask = logical(V.mask);
outDir = fullfile(root, 'results', 'fits'); if ~exist(outDir, 'dir'); mkdir(outDir); end; fid = fopen(fullfile(outDir, ['volume_' tag '.txt']), 'a');
MC = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', iter, 'burnin', 0.5, 'thinning', max(1, round(iter / 500)), ...
            'repetition', 4, 'overdisp', 0.01, 'parameterTransform', 'sigmoid', 'adaptStepSize', true, 'adaptCovariance', true, ...
            'bThreshold', 0.3, 'metric', {{'median', 'mean', 'std'}}, ...
            'lb', [0 0 0 0 0.001]);   % D* >= 0: the benchmark ran before the MCMC default D* >= 3 (mcmc_lb3 sets it)
BH = MC; BH.mcmcClass = 'mcmc_bayes'; BH.likelihood = 'marginal_S0noise'; BH.S0Param = 'S0';
BH.prior.hierarchical = struct('params', {{'f', 'D'}});   % option B: D* stays voxel-wise (its population mean did not converge in 5e4 it)
BH.autoMemManage = 0;   % one GPU partition (fits); the memory probe's short two-stage MRF fit on non-brain voxels can give a non-SPD stage-1 Sigma
RC = MC; RC.mcmcClass = 'mcmc_bayes'; RC.likelihood = 'rician';   % plain MCMC with the Rician likelihood, known sigma, no prior
BM = BH; BM.prior.mrf = struct('mode', '3d', 'tau', 2.5);
if strcmp(tag, 'smoke'); BM.prior.hierarchical.stage1RhatMax = Inf; end   % short smoke chains cannot pass the stage-1 check
for k = snrs
    y = double(V.(sprintf('y_snr%d', k)));
    for m = methods
        switch m{1}
            case 'askadam';    f = struct('solver', 'askadam', 'bThreshold', 0.3); E = [];
            case 'askadam_lr1e2'; f = struct('solver', 'askadam', 'bThreshold', 0.3, 'initialLearnRate', 1e-2, 'decayRate', 0); E = [];
            case 'askadam_linear'; f = struct('solver', 'askadam', 'bThreshold', 0.3, 'parameterTransform', 'linear'); E = [];
            case 'askadam_sine';   f = struct('solver', 'askadam', 'bThreshold', 0.3, 'parameterTransform', 'sine'); E = [];
            case 'askadam_lb3'; f = struct('solver', 'askadam', 'bThreshold', 0.3, 'lb', [0 0 0 3]); E = [];   % D* >= 3 um2/ms
            case 'askadam_tv'; f = struct('solver', 'askadam', 'bThreshold', 0.3, 'regmap', {{'f', 'D'}}, 'lambda', {{1e-3 / 0.05, 1e-3 / 1}}, ...
                                          'TVmode', '3D', 'voxelSize', [3 3 3]); E = [];   % lambda / typical value; no TV on D*
            case 'mcmc';       f = MC; E = [];
            case 'mcmc_lb3';   f = MC; f.lb = [0 0 0 3 0.001]; E = [];   % D* >= 3 um2/ms keeps D* away from D (f-D* ridge)
            case 'mcmc_rician'; f = RC; E = struct('noiseSigma', 1 / k);   % DRO: S0 = 1, noise SD 1/SNR
            case 'bayes_hier'; f = BH; E = struct('priorLabels', double(V.labels));
            case 'bayes_mrf';  f = BM; E = struct('priorLabels', double(V.labels));
        end
        rng(1); gpurng(1); t0 = tic; [txt, o] = evalc('gpuIVIM(b).estimate(y, mask, E, f)'); tt = toc(t0);
        S = struct('method', m{1}, 'snr', k, 'time', tt, 'fitting', f);
        if startsWith(m{1}, 'askadam'); S.est = o.final; else
            S.est = o.median; S.mean = o.mean; S.std = o.std; S.rhat = o.diagnostics.rhat;
            if isfield(o, 'hyper'); S.hyper = o.hyper; end
            if isfield(o, 'stage1'); S.stage1 = o.stage1; end
        end
        S.est = struct('f', S.est.f, 'D', S.est.D, 'Dstar', S.est.Dstar);
        save(fullfile(outDir, sprintf('volume_%s_%s_snr%d.mat', tag, m{1}, k)), '-struct', 'S', '-v7.3');
        rh = NaN; if isfield(S, 'rhat'); rh = max(cellfun(@(p) median(S.rhat.(p)(mask), 'omitnan'), {'f', 'D', 'Dstar'})); end
        l = sprintf('SNR %3d %-10s %7.1f s  GM median f %.4f D %.3f Dstar %.1f  median R-hat %.3f', k, m{1}, tt, ...
            median(S.est.f(V.labels == 1)), median(S.est.D(V.labels == 1)), median(S.est.Dstar(V.labels == 1)), rh);
        disp(l); fprintf(fid, '%s\n', l);
        if contains(txt, 'Segment = 2'); fprintf(fid, '  (fit was split into GPU partitions)\n'); end
    end
end
fclose(fid);
end
