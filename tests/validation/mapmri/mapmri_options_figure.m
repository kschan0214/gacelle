function mapmri_options_figure(outDir, dipyFile)
%MAPMRI_OPTIONS_FIGURE gpuMAPMRI options on one in vivo slice: the figures and numbers of the "Positivity" section of
% docs/supported_models/MAPMRI.rst (mapmri_options.png).
%
%   mapmri_options_figure(outDir)             GACELLE fits; writes outDir/mapmri_slice_data.mat for DIPY
%   mapmri_options_figure(outDir, dipyFile)   adds DIPY (dipy_mapmri_slice.py output) as the reference column
%
% Data: ds006181 sub-01 (OpenNeuro; downloaded to ~/Downloads/ds006181 by check_dwi_invivo_demo_data if absent),
% Delta 13 ms, slice round(0.6 nz). Options: lsq, askadam (whitened), admm (default: DIPY grid, 1000 iterations,
% E(0) = 1), admm with the scaled grid, admm with E(0) free, askadam + positivity (experimental). Differences are to
% DIPY's positivity fit when dipyFile is given, otherwise to admm (default). Writes mapmri_options.mat / .txt / .png.
%
% Kwok-Shing Chan, kchan2@mgh.harvard.edu. Date created: 25 November 2026
if ~exist(outDir, 'dir'); mkdir(outDir); end
addpath(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))); addpath_gacelle;
dwi_invivo_dir = fullfile('~/Downloads', 'ds006181'); check_dwi_invivo_demo_data;
P = fullfile(dwi_invivo_dir, 'derivatives', 'preprocessed_dwi', 'sub-01');
dwi = niftiread(fullfile(P, 'sub-01_preprocessed_dwi.nii.gz'));
bvals = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bval'), 'FileType', 'text'); bvecs = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bvec'), 'FileType', 'text');
BD = readmatrix(fullfile(P, 'sub-01_preprocessed.diffusionTime'), 'FileType', 'text'); dl = readmatrix(fullfile(P, 'sub-01_preprocessed.pulseWidth'), 'FileType', 'text');
s = BD == 13; zc = round(0.6 * size(dwi, 3));
y = single(dwi(:,:,zc,s)); mask = y(:,:,1,1) > 0; bvals = bvals(s); bvecs = bvecs(:, s); Delta = 13; delta = unique(dl(s)); %#ok<NASGU>
yd = squeeze(y); save(fullfile(outDir, 'mapmri_slice_data.mat'), 'mask', 'bvals', 'bvecs', 'Delta', 'delta', '-v7'); S = load(fullfile(outDir, 'mapmri_slice_data.mat')); S.y = yd; save(fullfile(outDir, 'mapmri_slice_data.mat'), '-struct', 'S', '-v7');
o = gpuMAPMRI(bvals / 1e3, bvecs, Delta, delta); m = mask;
cfgs = {{'lsq', struct('solver', 'lsq')}, {'askadam (whitened)', struct('solver', 'askadam')}, ...
        {'admm (default)', struct('solver', 'admm')}, {'admm, scaled grid', struct('solver', 'admm', 'posGridType', 'scaled')}, ...
        {'admm, E(0) free', struct('solver', 'admm', 'admmE0', false)}, {'askadam+positivity', struct('positivity', true)}};
X = cell(1, numel(cfgs)); tt = zeros(1, numel(cfgs));
for k = 1:numel(cfgs); t0 = tic; [~, out] = evalc('o.estimate(y, m, [], cfgs{k}{2})'); tt(k) = toc(t0); X{k} = out.final.derived; fprintf('%-20s %6.1f s\n', cfgs{k}{1}, tt(k)); end
u = struct('RTOP', 1e-9, 'RTAP', 1e-6, 'MSD', 1e6); mt = {'RTOP', 'RTAP', 'MSD'};
ti = cellfun(@(c) c{1}, cfgs, 'UniformOutput', false);
if nargin > 1 && exist(dipyFile, 'file')
    Dp = load(dipyFile); for j = 1:3; ref.(mt{j}) = double(Dp.pos.(mt{j})) * u.(mt{j}); end
    ti{end+1} = 'DIPY positivity'; tt(end+1) = Dp.pos.tt; refName = 'DIPY';
else
    for j = 1:3; ref.(mt{j}) = double(X{3}.(mt{j})); end; refName = 'admm (default)';
    fprintf('No DIPY result: differences are to admm (default). For DIPY run dipy_mapmri_slice.py on %s.\n', fullfile(outDir, 'mapmri_slice_data.mat'));
end
save(fullfile(outDir, 'mapmri_options.mat'), 'X', 'tt', 'ref', 'm', 'ti', '-v7');
fid = fopen(fullfile(outDir, 'mapmri_options.txt'), 'w'); pr = @(varargin) cellfun(@(id) fprintf(id, varargin{:}), {1, fid}, 'UniformOutput', false);
pr('One slice (%d voxels). |option / %s - 1|: median / P95\n', nnz(m), refName);
for k = 1:numel(cfgs)
    pr('%-20s %6.1f s:', ti{k}, tt(k));
    for j = 1:3; r = sort(abs(double(X{k}.(mt{j})(m)) ./ ref.(mt{j})(m) - 1)); pr('  %s %.1e / %.1e', mt{j}, r(ceil(end/2)), r(ceil(0.95*end))); end
    pr('\n');
end
fclose(fid);
Nc = numel(ti); rb = [[linspace(0,1,128)'; ones(128,1)], [linspace(0,1,128)'; linspace(1,0,128)'], [ones(128,1); linspace(1,0,128)']];
f = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 2100 1500]); t = tiledlayout(6, Nc, 'TileSpacing', 'compact', 'Padding', 'compact');
for j = 1:3
    v = sort(ref.(mt{j})(m)); cl = [0 v(round(0.99 * numel(v)))];
    for k = 1:Nc
        if k <= numel(cfgs); Z = double(X{k}.(mt{j})); else; Z = ref.(mt{j}); end
        nexttile((2*j-2)*Nc + k); imagesc(rot90(Z .* m), cl); axis image off; colormap(gca, gray); if k == Nc; colorbar; end
        if j == 1; title({ti{k}, sprintf('%.1f s', tt(k))}, 'FontSize', 9); end
        if k == 1; text(-10, 55, mt{j}, 'Rotation', 90, 'HorizontalAlignment', 'center', 'FontWeight', 'bold'); end
        nexttile((2*j-1)*Nc + k); imagesc(rot90((Z ./ ref.(mt{j}) - 1) .* m), [-0.1 0.1]); axis image off; colormap(gca, rb); if k == Nc; colorbar; end
        if k == 1; text(-10, 55, sprintf('%s / %s - 1', mt{j}, refName), 'Rotation', 90, 'HorizontalAlignment', 'center'); end
    end
end
title(t, sprintf('gpuMAPMRI options on one in vivo slice (ds006181, \\Delta 13 ms, order 6, Laplacian GCV); difference to %s, \\pm10%%', refName));
exportgraphics(f, fullfile(outDir, 'mapmri_options.png'), 'Resolution', 75);
end
