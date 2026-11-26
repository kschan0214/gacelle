function analyse_learning_rate_study(outDir)
% analyse_learning_rate_study(outDir) (results of run_benchmark('learningrate', outDir)): per model and setting, nMAE (median |error| / truth range, averaged over parameters; tensor models
% scored on derived metrics) at each budget and start, iterations used and time at the default budget; non-finite
% estimates counted. Ranking: robust accuracy (default budget, worse of the two starts, relative to the model's best)
% then speed (iterations used). Global choice: the fastest setting within 3 % of each model's best for most models.
O = outDir;   % GACELLE (the version that ran the study) must be on the path
d = dir(fullfile(O, '*.mat'));
tok = regexp({d.name}, '^(.+)_lr([\d.e-]+)_dec([\d.e-]+)_(demo|default)_it(\d+)\.mat$', 'tokens', 'once');
ok = ~cellfun(@isempty, tok); d = d(ok); tok = vertcat(tok{ok});
A = struct('model', tok(:,1), 'lr', num2cell(str2double(tok(:,2))), 'dec', num2cell(str2double(tok(:,3))), 'start', tok(:,4), 'it', num2cell(str2double(tok(:,5))), ...
           'nmae', NaN, 'nonfinite', NaN, 'niter', NaN, 'tt', NaN);
for k = 1:numel(d)
    X = load(fullfile(O, d(k).name)); [E, T, names] = score_pairs(A(k).model, X);
    v = NaN(1, numel(names)); nf = 0;
    for j = 1:numel(names)
        e = E{j} - T{j}; okk = isfinite(e); nf = nf + mean(~okk); v(j) = median(abs(e(okk))) / max(range(T{j}), eps);
    end
    A(k).nmae = mean(v); A(k).nonfinite = nf / max(numel(names), 1); A(k).tt = X.tt;
    if isfield(X.final, 'Niteration'); A(k).niter = double(X.final.Niteration); end
end
save(fullfile(O, 'lr_summary.mat'), 'A');
models = unique({A.model}, 'stable'); lrs = unique([A.lr]); decs = unique([A.dec]); its = unique([A.it]);
fid = fopen(fullfile(O, 'lr_results.txt'), 'w'); pr = @(varargin) cellfun(@(id) fprintf(id, varargin{:}), {1, fid}, 'UniformOutput', false);
pr('askadam initialLearnRate x decayRate per model (class default transform). nMAE = median |error| / truth range.\n');
pr('Rel = nMAE / best nMAE of the model at the default budget (worse of the two starts). niter / time at the default budget (demo start).\n');
W = struct();   % rel per model x setting
for m = models
    B = A(strcmp({A.model}, m{1}));
    pr('\n== %s\n  %-8s %-7s | rel (worse start) | nMAE demo / default start | nMAE @100 / @300 (demo) | niter | time  | nonfinite\n', m{1}, 'lr', 'decay');
    g = @(lr, dc, st, it) B([B.lr] == lr & [B.dec] == dc & strcmp({B.start}, st) & [B.it] == it);
    worst = NaN(numel(lrs), numel(decs));
    for i = 1:numel(lrs); for j = 1:numel(decs)
        a = g(lrs(i), decs(j), 'demo', 0); b = g(lrs(i), decs(j), 'default', 0);
        if ~isempty(a) && ~isempty(b); worst(i,j) = max(a.nmae, b.nmae); end
    end; end
    best = min(worst(:));
    for i = 1:numel(lrs); for j = 1:numel(decs)
        a = g(lrs(i), decs(j), 'demo', 0); b = g(lrs(i), decs(j), 'default', 0); if isempty(a) || isempty(b); continue; end
        c1 = g(lrs(i), decs(j), 'demo', 100); c3 = g(lrs(i), decs(j), 'demo', 300); e1 = NaN; e3 = NaN;
        if ~isempty(c1); e1 = c1.nmae; end; if ~isempty(c3); e3 = c3.nmae; end
        pr('  %-8g %-7g | %6.3f            | %.4f / %.4f           | %.4f / %.4f         | %5.0f | %5.1f | %.3f\n', lrs(i), decs(j), worst(i,j) / best, a.nmae, b.nmae, e1, e3, a.niter, a.tt, max(a.nonfinite, b.nonfinite));
    end; end
    W.(matlab.lang.makeValidName(m{1})) = struct('rel', worst / best, 'niter', reshape(arrayfun(@(i) getn(g(lrs(mod(i-1,numel(lrs))+1), decs(ceil(i/numel(lrs))), 'demo', 0)), 1:numel(worst)), size(worst)));
end
% global: per setting, number of models within 3 % and the median relative iterations
fn = fieldnames(W); R = cat(3, cellfun(@(f) W.(f).rel, fn, 'UniformOutput', false)); R = cat(3, R{:});
Nit = cellfun(@(f) W.(f).niter ./ median(W.(f).niter(:), 'omitnan'), fn, 'UniformOutput', false); Nit = cat(3, Nit{:});
pr('\n== global: models within 3 %% of their best (of %d), worst rel, median relative iterations\n  %-8s %-7s | within | worst rel | median iter ratio\n', numel(fn), 'lr', 'decay');
for i = 1:numel(lrs); for j = 1:numel(decs)
    pr('  %-8g %-7g | %6d | %8.3f  | %.2f\n', lrs(i), decs(j), nnz(R(i,j,:) <= 1.03), max(R(i,j,:)), median(Nit(i,j,:), 'omitnan'));
end; end
% per-model choice (the class defaults): among the settings within 3 % of the model's best, the fewest iterations
% (in steps of 50); several at the iteration limit: the lowest error
pr('\n== per-model choice: fastest setting within 3 %% of the best (rel / iterations)\n');
for i = 1:numel(fn)
    rel = W.(fn{i}).rel; nit = W.(fn{i}).niter; ok = find(rel <= 1.03);
    [~, o] = sortrows([round(nit(ok(:)) / 50), rel(ok(:))]); q = ok(o(1)); [a, b] = ind2sub(size(rel), q);
    pr('  %-15s initialLearnRate %-6g decayRate %-6g | rel %.3f  iterations %5.0f\n', fn{i}, lrs(a), decs(b), rel(q), nit(q));
end
fclose(fid);
% figure: rel per model (rows) x setting (columns)
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1300 650]);
M = reshape(permute(R, [3 1 2]), numel(fn), []); imagesc(min(M, 1.5), [1 1.5]); colorbar; colormap(gca, flipud(hot));
lab = arrayfun(@(k) sprintf('%g/%g', lrs(mod(k-1,numel(lrs))+1), decs(ceil(k/numel(lrs)))), 1:size(M,2), 'UniformOutput', false);
set(gca, 'YTick', 1:numel(fn), 'YTickLabel', fn, 'XTick', 1:size(M,2), 'XTickLabel', lab, 'XTickLabelRotation', 60);
title('nMAE / model best (worse of two starts), default budget; columns: initialLearnRate / decayRate');
exportgraphics(f, fullfile(O, 'fig_lr_rel.png'), 'Resolution', 100);
end
function n = getn(a)
if isempty(a); n = NaN; else; n = a.niter; end
end
