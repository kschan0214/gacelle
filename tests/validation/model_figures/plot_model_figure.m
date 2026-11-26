function plot_model_figure(R, mask, show, file)
%PLOT_MODEL_FIGURE draws the figure of model_figure from its saved results (R, mask, show in <model>_figure.mat):
%   S = load('NODDI_figure.mat'); plot_model_figure(S.R, S.mask, S.show, 'NODDI_figure.png')
% figure: rows = parameters, columns = runs (middle slice)
s = ceil(size(mask, 3) / 2); nr = size(show, 1); nc = numel(R);
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 300*nc + 80 270*nr]);
tl = tiledlayout(nr, nc, 'TileSpacing', 'compact', 'Padding', 'compact');
for p = 1:nr
    cl = show{p,2};
    if isempty(cl); v = R(1).maps.(show{p,1}); v = sort(v(mask)); cl = [0 v(round(0.99*numel(v)))]; end
    for r = 1:nc
        ax = nexttile(tl); v = R(r).maps.(show{p,1});
        if isempty(v); axis off; text(0.5, 0.5, 'n/a', 'HorizontalAlignment', 'center'); else; imagesc(rot90(v(:,:,s) .* mask(:,:,s)), cl); axis image off; end
        colormap(ax, gray); clim(ax, cl);   % also on n/a panels, so the colour bar of the row is right
        if r == nc; colorbar(ax); end
        if p == 1; t = sprintf('%s\n%.1f s', R(r).label, R(r).tt); if isfinite(R(r).rhat); t = sprintf('%s, R-hat %.2f', t, R(r).rhat); end; title(t, 'FontSize', 10, 'Interpreter', 'none'); end
        if r == 1; text(-0.06, 0.5, show{p,1}, 'Units', 'normalized', 'Rotation', 90, 'HorizontalAlignment', 'center', 'FontWeight', 'bold', 'Interpreter', 'none'); end
    end
end
exportgraphics(f, file, 'Resolution', 80);
end
