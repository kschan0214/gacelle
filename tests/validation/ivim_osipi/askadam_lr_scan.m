% askadam learning-rate settings between the old (3e-3 / 2e-3) and new (1e-2 / 0) IVIM default, whole DRO volume.
P = bench_paths(); root = P.work; out = fullfile(root, 'results', 'askadam_check'); if ~exist(out, 'dir'); mkdir(out); end
V = load(fullfile(root, 'results', 'data', 'dro_volumes.mat')); b = double(V.b(:)) / 1e3; mask = logical(V.mask);
S = load(fullfile(root, 'results', 'data', 'dro_sample.mat')); sz = size(mask);
cv = @(i) sub2ind(sz, 0, 0, 0); [a1, a2, a3] = ind2sub(fliplr(sz), double(S.idx_GM(:))); gm = sub2ind(sz, a3, a2, a1);
L = [3e-3 2e-3; 5e-3 0; 1e-2 5e-4; 1e-2 2e-3; 1e-2 0];
fid = fopen(fullfile(out, 'askadam_lr_scan.txt'), 'w'); R = struct('snr', {}, 'lr', {}, 'est', {});
for k = [50 100 200]
    y = double(V.(sprintf('y_snr%d', k)));
    for q = 1:size(L, 1)
        f = struct('solver', 'askadam', 'bThreshold', 0.3, 'initialLearnRate', L(q, 1), 'decayRate', L(q, 2));
        rng(1); gpurng(1); t0 = tic; [txt, o] = evalc('gpuIVIM(b).estimate(y, mask, [], f)'); tt = toc(t0); P = o.final;
        it = regexp(txt, 'Final #iterations\s*=\s*(\d+)', 'tokens', 'once');
        rm = @(x, t) 100 * sqrt(mean(((x(gm) - t) / t).^2)); bi = @(x, t) 100 * (median(x(gm)) - t) / t;
        l = sprintf('SNR %3d lr %.0e decay %.0e it %5s %5.1f s | f bias %+5.0f RMSE %4.0f | D bias %+4.1f RMSE %4.1f | Dstar bias %+4.0f RMSE %3.0f', ...
            k, L(q, 1), L(q, 2), it{1}, tt, bi(P.f, 0.044), rm(P.f, 0.044), bi(P.D, 0.81), rm(P.D, 0.81), bi(P.Dstar, 84), rm(P.Dstar, 84));
        disp(l); fprintf(fid, '%s\n', l); R(end+1) = struct('snr', k, 'lr', L(q, :), 'est', P); %#ok<SAGROW>
    end
end
fclose(fid); save(fullfile(out, 'askadam_lr_scan.mat'), 'R', 'L', '-v7.3');
