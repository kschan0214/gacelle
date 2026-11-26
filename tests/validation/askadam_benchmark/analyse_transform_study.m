function analyse_transform_study(outDir)
% analyse_transform_study(outDir) (results of run_benchmark('transform', outDir)): per model, per transform / start / budget: RMSE (normalised by the truth range), bias, RMSE in the
% lowest 5 % of each parameter's truth range (near the lower bound for fractions), time. Table + figures.
O = outDir;   % GACELLE (the version that ran the study) must be on the path
d = dir(fullfile(O, '*.mat')); if isempty(d); error('no results'); end
tok = regexp({d.name}, '^(.+)_(sigmoid|linear|sine)_(demo|default)_it(\d+)\.mat$', 'tokens', 'once');
ok = ~cellfun(@isempty, tok); d = d(ok); tok = vertcat(tok{ok});
models = unique(tok(:,1), 'stable'); pts = {'sigmoid', 'linear', 'sine'};
fid = fopen(fullfile(O, 'bench_results.txt'), 'w'); pr = @(varargin) cellfun(@(id) fprintf(id, varargin{:}), {1, fid}, 'UniformOutput', false);
pr('askadam parameterTransform per model (demo noise-propagation phantoms). nRMSE = RMSE / (truth range), averaged over the scored parameters;\n');
pr('low5 = nRMSE in the lowest 5 %% of each truth range; |bias| = mean over parameters of |median error| / range. Budget it0 = demo/class default.\n');
Sum = struct('model', {}, 'start', {}, 'it', {}, 'pt', {}, 'nrmse', {}, 'nmae', {}, 'low5', {}, 'bias', {}, 'tt', {}, 'per', {});
for m = models.'
    pr('\n== %s\n', m{1});
    for st = {'demo', 'default'}
        for it = unique(str2double(tok(strcmp(tok(:,1), m{1}), 4))).'
            for p = pts
                k = find(strcmp(tok(:,1), m{1}) & strcmp(tok(:,2), p{1}) & strcmp(tok(:,3), st{1}) & str2double(tok(:,4)) == it);
                if isempty(k); continue; end
                X = load(fullfile(O, d(k).name)); [E, T, names] = score_pairs(m{1}, X);
                if isempty(names); pr('  %-8s %-7s it%-5d no scored parameters\n', p{1}, st{1}, it); continue; end
                nr = zeros(1, numel(names)); lo = nr; bi = nr; ma = nr;
                for j = 1:numel(names)
                    t = T{j}; e = E{j} - t; rg = max(range(t), eps); ok2 = isfinite(e);
                    nr(j) = sqrt(mean(e(ok2).^2)) / rg; bi(j) = abs(median(e(ok2))) / rg; ma(j) = median(abs(e(ok2))) / rg;
                    low = t <= min(t) + 0.05 * rg & ok2; lo(j) = sqrt(mean(e(low).^2)) / rg;
                end
                Sum(end+1) = struct('model', m{1}, 'start', st{1}, 'it', it, 'pt', p{1}, 'nrmse', mean(nr), 'nmae', mean(ma), 'low5', mean(lo), 'bias', mean(bi), 'tt', X.tt, ...
                                    'per', {[names(:), num2cell(nr(:))]}); %#ok<AGROW>
                pr('  %-8s start %-7s it%-5d | nRMSE %.4f  nMAE %.4f  low5 %.4f  |bias| %.4f | %6.1f s | %s\n', p{1}, st{1}, it, mean(nr), mean(ma), mean(lo), mean(bi), X.tt, ...
                   strjoin(cellfun(@(a, b) sprintf('%s %.3f', a, b), names(:).', num2cell(nr), 'UniformOutput', false), ', '));
            end
        end
    end
end
% ranking: per model, default budget and demo start first
pr('\n== ranking by nMAE (median |error| / range; robust to the few blown-up voxels), start demo, default budget then 300; [nRMSE]\n');
for m = models.'
    for it = [0 300]
        s = Sum(strcmp({Sum.model}, m{1}) & strcmp({Sum.start}, 'demo') & [Sum.it] == it); if isempty(s); continue; end
        [~, o] = sort([s.nmae]); pr('  %-15s it%-4d: %s\n', m{1}, it, strjoin(arrayfun(@(q) sprintf('%s %.4f [%.3f] (%.0f s)', q.pt, q.nmae, q.nrmse, q.tt), s(o), 'UniformOutput', false), '  <  '));
    end
end
fclose(fid);
save(fullfile(O, 'bench_summary.mat'), 'Sum');
% figure: nRMSE per model and transform, 4 panels (start x budget)
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1400 800]); tl = tiledlayout(2, 2, 'TileSpacing', 'compact');
for st = {'demo', 'default'}
    for it = [0 300]
        nexttile(tl); V = nan(numel(models), 3);
        for i = 1:numel(models); for j = 1:3
            q = Sum(strcmp({Sum.model}, models{i}) & strcmp({Sum.start}, st{1}) & [Sum.it] == it & strcmp({Sum.pt}, pts{j}));
            if ~isempty(q); V(i, j) = q.nmae; end
        end; end
        bar(V); set(gca, 'XTick', 1:numel(models), 'XTickLabel', models, 'XTickLabelRotation', 40, 'YScale', 'log', 'YLim', [4e-3 1]); ylabel('nMAE (median |error| / range)');
        title(sprintf('start %s, budget %s', st{1}, ternary(it == 0, 'default', '300'))); legend(pts, 'Location', 'northwest'); grid on;
    end
end
exportgraphics(f, fullfile(O, 'fig_bench_nmae.png'), 'Resolution', 100);
end

function o = ternary(c, a, b)
if c; o = a; else; o = b; end
end
