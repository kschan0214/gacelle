% Why is askadam D* low? GM sample of the DRO (2000 voxels), SNR 200 and noiseless; one change per variant.
P = bench_paths(); root = P.work; out = fullfile(root, 'results', 'askadam_check'); if ~exist(out, 'dir'); mkdir(out); end
X = load(fullfile(root, 'results', 'data', 'dro_sample.mat')); b = double(X.b(:)) / 1e3;
truth = [1 0.044 0.81 84];   % S0, f, D, Dstar
base = struct('solver', 'askadam', 'bThreshold', 0.3);
V = {'default', struct();
     'no early stop (tol 0, convergenceValue 0)', struct('tol', 0, 'convergenceValue', 0);
     'no early stop, 5e4 iterations', struct('tol', 0, 'convergenceValue', 0, 'iteration', 5e4);
     'learning rate 0.01, no decay', struct('initialLearnRate', 0.01, 'decayRate', 0);
     'start at the truth', struct('start', truth);
     'Dstar ub 50 (old default)', struct('ub', [2 1 3.5 50]);
     'loss L2', struct('lossFunction', 'L2');
     'linear transform', struct('parameterTransform', 'linear')};
fid = fopen(fullfile(out, 'askadam_check.txt'), 'w'); R = struct();
for src = {'snr200', 'noiseless'}
    y = double(X.(['sig_GM_' src{1}])); N = size(y, 1); data = reshape(y, [N 1 1 numel(b)]);
    for v = 1:size(V, 1)
        f = base; fn = fieldnames(V{v, 2}); for k = 1:numel(fn); f.(fn{k}) = V{v, 2}.(fn{k}); end
        rng(1); gpurng(1); t0 = tic; [txt, o] = evalc('gpuIVIM(b).estimate(data, true(N, 1), [], f)'); tt = toc(t0);
        it = regexp(txt, 'Final #iterations\s*=\s*(\d+)', 'tokens', 'once'); if isempty(it); it = {'?'}; end
        P = o.final; e = @(x, t) 100 * (median(x(:)) - t) / t;
        l = sprintf('%-9s %-44s it %6s %6.1f s | f %+6.1f%%  D %+5.1f%%  Dstar %+6.1f%% (median %5.1f, IQR %5.1f) | loss %.2e', src{1}, V{v, 1}, it{1}, tt, ...
            e(P.f, 0.044), e(P.D, 0.81), e(P.Dstar, 84), median(P.Dstar(:)), iqr(P.Dstar(:)), mean(o.final.loss(:)));
        disp(l); fprintf(fid, '%s\n', l); R.(src{1})(v).name = V{v, 1}; R.(src{1})(v).est = [P.f(:) P.D(:) P.Dstar(:)]; R.(src{1})(v).txt = txt;
    end
end
fclose(fid); save(fullfile(out, 'askadam_check.mat'), 'R', 'V');
