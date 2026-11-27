% askadam + 3D TV on f, D, D* (whole DRO volume), lambda per map scaled by its typical value (f 0.05, D 1, D* 50 um2/ms)
P = bench_paths(); root = P.work; out = fullfile(root, 'results', 'askadam_tv'); if ~exist(out, 'dir'); mkdir(out); end
V = load(fullfile(root, 'results', 'data', 'dro_volumes.mat')); b = double(V.b(:)) / 1e3; mask = logical(V.mask);
S = load(fullfile(root, 'results', 'data', 'dro_sample.mat')); sz = size(mask);
ix = @(i) sub2ind(sz, 0, 0, 0); conv = @(idx) idx; [a1, a2, a3] = ind2sub(fliplr(sz), double(S.idx_GM(:))); gm = sub2ind(sz, a3, a2, a1);
[a1, a2, a3] = ind2sub(fliplr(sz), double(S.idx_WM(:))); wm = sub2ind(sz, a3, a2, a1);
lams = [0 1e-5 1e-4 1e-3 1e-2]; typ = [0.05 1 50];
fid = fopen(fullfile(out, 'askadam_tv_scan.txt'), 'w'); R = struct('snr', {}, 'lambda', {}, 'est', {}, 'time', {});
for k = [20 50 200]
    y = double(V.(sprintf('y_snr%d', k)));
    for lam = lams
        f = struct('solver', 'askadam', 'bThreshold', 0.3);
        if lam > 0; f.regmap = {'f', 'D', 'Dstar'}; f.lambda = num2cell(lam ./ typ); f.TVmode = '3D'; f.voxelSize = [3 3 3]; else; f.lambda = 0; end
        rng(1); gpurng(1); t0 = tic; [txt, o] = evalc('gpuIVIM(b).estimate(y, mask, [], f)'); tt = toc(t0); P = o.final;
        rm = @(x, i, t) 100 * sqrt(mean(((x(i) - t) / t).^2)); bi = @(x, i, t) 100 * (median(x(i)) - t) / t;
        l = sprintf('SNR %3d lambda %.0e %5.1f s | GM f %+4.0f/%4.0f D %+5.1f/%4.1f Dstar %+4.0f/%3.0f | WM f %+4.0f/%4.0f D %+5.1f/%4.1f Dstar %+4.0f/%3.0f   (bias/RMSE %%)', k, lam, tt, ...
            bi(P.f, gm, 0.044), rm(P.f, gm, 0.044), bi(P.D, gm, 0.81), rm(P.D, gm, 0.81), bi(P.Dstar, gm, 84), rm(P.Dstar, gm, 84), ...
            bi(P.f, wm, 0.033), rm(P.f, wm, 0.033), bi(P.D, wm, 0.86), rm(P.D, wm, 0.86), bi(P.Dstar, wm, 76), rm(P.Dstar, wm, 76));
        disp(l); fprintf(fid, '%s\n', l); R(end+1) = struct('snr', k, 'lambda', lam, 'est', P, 'time', tt); %#ok<SAGROW>
    end
end
fclose(fid); save(fullfile(out, 'askadam_tv_scan.mat'), 'R', 'lams', 'typ', '-v7.3');
