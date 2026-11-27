% Why does the plain MCMC f map look different in vivo? Same slab and settings as model_figure('IVIM'), keeping median,
% mean, std and the posterior samples. Output: results/invivo/mcmc_check.mat/.txt/.png
P = bench_paths(); root = P.work; out = fullfile(root, 'results', 'invivo'); if ~exist(out, 'dir'); mkdir(out); end
X = load_ivim_demo(3, P.data);
MC = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', 4e4, 'burnin', 0.5, 'thinning', 20, 'repetition', 2, ...
            'parameterTransform', 'sigmoid', 'adaptStepSize', true, 'adaptCovariance', true, 'bThreshold', 0.3, 'metric', {{'median', 'mean', 'std'}}, 'lb', [0 0 0 0 0.001]);   % no D* bound (the class default for MCMC is now D* >= 3)
rng(892396); gpurng(892396); [~, o] = evalc('gpuIVIM(X.b).estimate(X.y, X.mask, [], MC)');
gm = X.labels == 1; wm = X.labels == 2;
fid = fopen(fullfile(out, 'mcmc_check.txt'), 'w');
for t = {gm, 'GM'; wm, 'WM'}'
    i = t{1};
    l = sprintf('%s: f median-of-posterior-medians %.3f, of means %.3f, posterior SD %.3f | D* medians %.1f, means %.1f | voxels with f posterior SD > 0.1: %.0f%%', t{2}, ...
        median(o.median.f(i)), median(o.mean.f(i)), median(o.std.f(i)), median(o.median.Dstar(i)), median(o.mean.Dstar(i)), 100 * mean(o.std.f(i) > 0.1));
    disp(l); fprintf(fid, '%s\n', l);
end
fclose(fid);
% posterior of f for a few GM voxels with large mean - median difference
d = o.mean.f - o.median.f; d(~(gm & logical(o.mask))) = -Inf; [~, ord] = sort(d(:), 'descend'); pick = ord([1 10 100 1000]);
post = o.posterior; s = 2;   % middle slice of the slab for the maps
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1200 600]); tl = tiledlayout(2, 4, 'TileSpacing', 'compact');
P = {o.median.f, 'f posterior median', [0 0.3]; o.mean.f, 'f posterior mean', [0 0.3]; o.std.f, 'f posterior SD', [0 0.3]; o.median.Dstar, 'D* posterior median', [0 100]};
for k = 1:4; nexttile; imagesc(rot90(P{k,1}(:,:,s) .* X.mask(:,:,s)), P{k,3}); axis image off; colormap(gca, gray); colorbar; title(P{k,2}); end
[~, vi] = ismember(pick, find(logical(o.mask)));   % index among masked voxels
fm = logical(o.mask); fp = samples_per_voxel(post.f, fm); Dp = samples_per_voxel(post.Dstar, fm);   % out.mask: background voxels removed by gpuIVIM
for k = 1:4
    nexttile; scatter(fp(vi(k), :), Dp(vi(k), :), 4, 'filled', 'MarkerFaceAlpha', 0.3); xlim([0 1]); ylim([0 100]); xlabel('f'); ylabel('D*');
    title(sprintf('GM voxel, mean %.2f median %.2f', o.mean.f(pick(k)), o.median.f(pick(k))), 'FontSize', 8);
end
title(tl, 'Plain MCMC in vivo (Gaussian likelihood, uniform priors): posterior summaries and f-D* posterior samples');
exportgraphics(f, fullfile(out, 'mcmc_check.png'), 'Resolution', 80);
S = struct('median', o.median, 'mean', o.mean, 'std', o.std, 'pick', pick, 'mask', X.mask, 'labels', X.labels, 'settings', MC);
save(fullfile(out, 'mcmc_check.mat'), '-struct', 'S', '-v7.3');

function V = samples_per_voxel(A, mask)
% posterior samples -> [Nmasked, Nsamples]: image-space layout [x,y,z,...] or voxel layout with one dimension = nnz(mask)
if ndims(A) >= 3 && isequal(size(A, 1:3), size(mask, 1:3))
    A = reshape(A, numel(mask), []); V = A(mask(:), :);
else
    d = find(size(A) == nnz(mask), 1); V = reshape(permute(A, [d, setdiff(1:ndims(A), d)]), nnz(mask), []);
end
end
