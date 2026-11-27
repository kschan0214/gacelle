% askadam in vivo (same slab as model_figure('IVIM')): sigmoid vs linear vs sine transform. Output: results/invivo/askadam_transform.*
P = bench_paths(); root = P.work; out = fullfile(root, 'results', 'invivo'); if ~exist(out, 'dir'); mkdir(out); end
X = load_ivim_demo(3, P.data); C = {'sigmoid', struct(); 'linear', struct('parameterTransform', 'linear'); 'sine', struct('parameterTransform', 'sine')}; fid = fopen(fullfile(out, 'askadam_transform.txt'), 'w'); E = cell(1, 3);
for c = 1:3
    f = struct('solver', 'askadam', 'bThreshold', 0.3); fn = fieldnames(C{c, 2}); for q = 1:numel(fn); f.(fn{q}) = C{c, 2}.(fn{q}); end
    rng(892396); gpurng(892396); [~, o] = evalc('gpuIVIM(X.b).estimate(X.y, X.mask, [], f)'); E{c} = o.final;
    l = sprintf('askadam %-8s GM f %.3f D %.3f Dstar %5.1f | WM f %.3f D %.3f Dstar %5.1f', C{c, 1}, median(o.final.f(X.labels == 1)), median(o.final.D(X.labels == 1)), median(o.final.Dstar(X.labels == 1)), ...
        median(o.final.f(X.labels == 2)), median(o.final.D(X.labels == 2)), median(o.final.Dstar(X.labels == 2)));
    disp(l); fprintf(fid, '%s\n', l);
end
fclose(fid); P = {'f', [0 0.3]; 'D', [0 3]; 'Dstar', [0 100]}; s = 2;
fg = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 760 720]); tiledlayout(3, 3, 'TileSpacing', 'compact');
for p = 1:3; for c = 1:3; nexttile; imagesc(rot90(E{c}.(P{p,1})(:,:,s) .* X.mask(:,:,s)), P{p,2}); axis image off; colormap gray; colorbar; title(sprintf('askadam %s: %s', C{c,1}, P{p,1}), 'FontSize', 8); end; end
exportgraphics(fg, fullfile(out, 'askadam_transform.png'), 'Resolution', 80); save(fullfile(out, 'askadam_transform.mat'), 'E', 'C');
