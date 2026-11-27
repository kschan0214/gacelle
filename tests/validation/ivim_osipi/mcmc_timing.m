% MCMC time vs number of voxels (gpuIVIM, MH, 2e4 iterations, 4 chains), generic GM SNR 50 signals repeated
P = bench_paths(); root = P.work; if ~exist(fullfile(root, 'results', 'fits'), 'dir'); mkdir(fullfile(root, 'results', 'fits')); end; X = load(fullfile(root, 'results', 'data', 'generic_sample.mat')); b = double(X.b(:)) / 1e3;
MC = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', 2e4, 'burnin', 1e4, 'repetition', 4, 'overdisp', 0.01, ...
            'parameterTransform', 'sigmoid', 'adaptStepSize', true, 'adaptCovariance', true, 'bThreshold', 0.3);
fid = fopen(fullfile(root, 'results', 'fits', 'mcmc_timing.txt'), 'w');
for N = [200 2000 20000 50000]
    y = repmat(double(X.sig_GM_snr50), ceil(N / 300), 1); y = y(1:N, :);
    t0 = tic; [~, o] = evalc('gpuIVIM(b).estimate(reshape(y, [N 1 1 numel(b)]), true(N, 1), [], MC)'); tt = toc(t0);
    fprintf(fid, 'N %6d  %7.1f s\n', N, tt); fprintf('N %6d  %7.1f s\n', N, tt);
end
fclose(fid);
