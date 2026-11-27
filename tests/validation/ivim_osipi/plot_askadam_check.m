% maps of the whole-volume askadam variants (results/askadam_check/askadam_check_volume.mat) next to the ground truth
P = bench_paths(); root = P.work; out = fullfile(root, 'results', 'askadam_check'); if ~exist(out, 'dir'); mkdir(out); end
load(fullfile(out, 'askadam_check_volume.mat'), 'R'); R = R(2:end);   % first element is the empty initialiser
V = load(fullfile(root, 'results', 'data', 'dro_volumes.mat'), 'fraction', 'mask'); m = logical(V.mask); fr = double(V.fraction);
T = struct('f', fr(:,:,:,1)*0.044 + fr(:,:,:,2)*0.033, 'D', fr(:,:,:,1)*0.81 + fr(:,:,:,2)*0.86 + fr(:,:,:,3)*3, 'Dstar', fr(:,:,:,1)*84 + fr(:,:,:,2)*76);
z = round(size(m, 3)/2) + 4; P = {'f', [0 0.15]; 'D', [0 3.5]; 'Dstar', [0 100]};
for k = [200 20]
    r = R([R.snr] == k); f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 230*(numel(r)+1) 700]);
    tl = tiledlayout(3, numel(r) + 1, 'TileSpacing', 'compact', 'Padding', 'compact');
    for p = 1:3
        for c = 0:numel(r)
            nexttile; if c == 0; v = T.(P{p,1}); t = 'ground truth'; else; v = r(c).est.(P{p,1}); t = r(c).name; end
            imagesc(rot90(v(:,:,z) .* m(:,:,z)), P{p,2}); axis image off; colormap gray;
            if p == 1; title(t, 'FontSize', 8, 'Interpreter', 'none'); end
            if c == 0; text(-0.1, 0.5, P{p,1}, 'Units', 'normalized', 'Rotation', 90, 'FontWeight', 'bold', 'HorizontalAlignment', 'center'); end
            if c == numel(r); colorbar; end
        end
    end
    title(tl, sprintf('gpuIVIM askadam on the whole DRO, SNR %d', k)); exportgraphics(f, fullfile(out, sprintf('askadam_variants_snr%d.png', k)), 'Resolution', 80);
end
