% askadam on the whole DRO volume (67102 voxels) vs the 2000-voxel GM sample: Adam epsilon and learning rate. SNR 200 and 20.
P = bench_paths(); root = P.work; out = fullfile(root, 'results', 'askadam_check'); if ~exist(out, 'dir'); mkdir(out); end
V = load(fullfile(root, 'results', 'data', 'dro_volumes.mat')); b = double(V.b(:)) / 1e3; mask = logical(V.mask);
S = load(fullfile(root, 'results', 'data', 'dro_sample.mat')); gm = S.idx_GM(:); wm = S.idx_WM(:);
idxM = @(i) i;   % sample indices are in C order of the python volume; convert to MATLAB order
sz = size(mask); [a1, a2, a3] = ind2sub(fliplr(sz), double(gm)); gmM = sub2ind(sz, a3, a2, a1); [a1, a2, a3] = ind2sub(fliplr(sz), double(wm)); wmM = sub2ind(sz, a3, a2, a1);
base = struct('solver', 'askadam', 'bThreshold', 0.3);
C = {'default', struct();
     'adamupdateEpsilonScaling voxel', struct('adamupdateEpsilonScaling', 'voxel');
     'learning rate 0.01, no decay', struct('initialLearnRate', 0.01, 'decayRate', 0);
     'epsilon voxel + lr 0.01, no decay', struct('adamupdateEpsilonScaling', 'voxel', 'initialLearnRate', 0.01, 'decayRate', 0)};
fid = fopen(fullfile(out, 'askadam_check_volume.txt'), 'w'); R = struct();
for k = [200 20]
    y = double(V.(sprintf('y_snr%d', k)));
    for c = 1:size(C, 1)
        f = base; fn = fieldnames(C{c, 2}); for q = 1:numel(fn); f.(fn{q}) = C{c, 2}.(fn{q}); end
        rng(1); gpurng(1); t0 = tic; [txt, o] = evalc('gpuIVIM(b).estimate(y, mask, [], f)'); tt = toc(t0);
        it = regexp(txt, 'Final #iterations\s*=\s*(\d+)', 'tokens', 'once'); if isempty(it); it = {'?'}; end
        P = o.final; e = @(x, i, t) 100 * (median(x(i)) - t) / t;
        l = sprintf('SNR %3d %-36s it %6s %5.1f s | GM f %+6.1f%% D %+5.1f%% Dstar %+6.1f%% | WM f %+6.1f%% Dstar %+6.1f%%', k, C{c, 1}, it{1}, tt, ...
            e(P.f, gmM, 0.044), e(P.D, gmM, 0.81), e(P.Dstar, gmM, 84), e(P.f, wmM, 0.033), e(P.Dstar, wmM, 76));
        disp(l); fprintf(fid, '%s\n', l); R(end+1).snr = k; R(end).name = C{c, 1}; R(end).est = P; %#ok<SAGROW>
    end
end
fclose(fid); save(fullfile(out, 'askadam_check_volume.mat'), 'R', 'C', '-v7.3');
