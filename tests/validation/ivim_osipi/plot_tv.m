% askadam + 3D TV maps (results/askadam_tv/askadam_tv_scan.mat) next to the ground truth, SNR 20 and 50
P = bench_paths(); root = P.work; out = fullfile(root, 'results', 'askadam_tv'); if ~exist(out, 'dir'); mkdir(out); end
load(fullfile(out, 'askadam_tv_scan.mat'), 'R');
V = load(fullfile(root, 'results', 'data', 'dro_volumes.mat'), 'fraction', 'mask'); m = logical(V.mask); fr = double(V.fraction);
T = struct('f', fr(:,:,:,1)*0.044 + fr(:,:,:,2)*0.033, 'D', fr(:,:,:,1)*0.81 + fr(:,:,:,2)*0.86 + fr(:,:,:,3)*3, 'Dstar', fr(:,:,:,1)*84 + fr(:,:,:,2)*76);
z = round(size(m, 3)/2) + 4; P = {'f', [0 0.15]; 'D', [0 3.5]; 'Dstar', [0 100]};
for k = [20 50 200]
    r = R([R.snr] == k); f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 210*(numel(r)+1) 680]);
    tl = tiledlayout(3, numel(r) + 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    for p = 1:3
        for c = 0:numel(r)
            nexttile; if c == 0; v = T.(P{p,1}); t = 'ground truth'; else; v = r(c).est.(P{p,1}); t = sprintf('lambda %g', r(c).lambda); end
            imagesc(rot90(v(:,:,z) .* m(:,:,z)), P{p,2}); axis image off; colormap gray; title(t, 'FontSize', 8);
            if c == 0; text(-0.1, 0.5, P{p,1}, 'Units', 'normalized', 'Rotation', 90, 'FontWeight', 'bold', 'HorizontalAlignment', 'center'); end
            if c == numel(r); colorbar; end
        end
    end
    title(tl, sprintf('gpuIVIM askadam + 3D TV on f, D, D* (lambda per map / typical value), DRO SNR %d', k));
    exportgraphics(f, fullfile(out, sprintf('askadam_tv_snr%d.png', k)), 'Resolution', 80);
end
