function dki_options_figure(outDir, smoke)
%DKI_OPTIONS_FIGURE gpuDKI options on the public demo data: the figure and numbers of the docs section "Black voxels in
% the kurtosis maps" (docs/supported_models/DKI.rst, docs/getting_started/_images/dki_black_voxels_tv.png).
%
%   dki_options_figure(outDir)          13-slice slab through the corpus callosum (about 20 min on an L40S)
%   dki_options_figure(outDir, true)    smoke test: 2 slices, 300 iterations
%
% Data: ds006181 sub-01 (OpenNeuro; downloaded to ~/Downloads/ds006181 by check_dwi_invivo_demo_data if absent),
% Delta 13 ms, b <= 2.5 ms/um2. askadam with the class defaults ('L2' loss unless stated): no constraint / constraint
% (lambda 1) / + joint TV of the kurtosis tensor (normalised lambda 0.3, 1) / + element-wise TV (0.1, 0.35) /
% constraint with the 'L1' loss; optional MRtrix dwi2tensor -dkt -constrain column (GACELLE_MRTRIX_BIN). Writes dki_options.mat (index maps, times), dki_options.txt (black voxels, white-matter
% medians) and dki_options.png to outDir.
%
% Kwok-Shing Chan, kchan2@mgh.harvard.edu. Date created: 25 November 2026
if nargin < 2; smoke = false; end
O = outDir; if ~exist(O, 'dir'); mkdir(O); end
diary(fullfile(O, 'dki_options.log'));
addpath(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))); addpath_gacelle;
dwi_invivo_dir = fullfile('~/Downloads', 'ds006181'); check_dwi_invivo_demo_data;
P = fullfile(dwi_invivo_dir, 'derivatives', 'preprocessed_dwi', 'sub-01');
dwi = niftiread(fullfile(P, 'sub-01_preprocessed_dwi.nii.gz')); info = niftiinfo(fullfile(P, 'sub-01_preprocessed_dwi.nii.gz'));
bval = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bval'), 'FileType', 'text') / 1e3; bvec = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bvec'), 'FileType', 'text');
BD = readmatrix(fullfile(P, 'sub-01_preprocessed.diffusionTime'), 'FileType', 'text');
idx = BD == min(BD) & bval <= 2.5; dwi = dwi(:,:,:,idx); bval = bval(idx); bvec = bvec(:,idx);
mask = dwi(:,:,:,1) > 0; nz = size(mask, 3); zc = round(0.6*nz);
if smoke; zr = zc:zc+1; else; zr = max(1, zc-6):min(nz, zc+6); end
dwi = dwi(:,:,zr,:); mask = mask(:,:,zr); vox = double(info.PixelDimensions(1:3));
fprintf('ds006181 sub-01: %d volumes, slab z %d-%d, %d voxels\n', numel(bval), zr(1), zr(end), nnz(mask));
con = struct('lambda', 1);
tv  = @(l, t) struct('constraint', con, 'lambda', l, 'regmap', 'W', 'TVtype', t, 'TVmode', '3D', 'voxelSize', vox, 'TVnormalise', true);
cfg = {'no constraint', struct(); 'constraint', struct('constraint', con); ...
       'joint TV 0.3', tv(0.3, 'joint'); 'joint TV 1', tv(1, 'joint'); ...
       'element TV 0.1', tv(0.1, 'element'); 'element TV 0.35', tv(0.35, 'element'); ...
       'constraint, L1 loss', struct('constraint', con, 'lossFunction', 'L1')};
R = struct('name', {}, 'D', {}, 'tt', {}, 'scale', {});
for k = 1:size(cfg, 1)
    f = cfg{k,2}; f.solver = 'askadam'; if ~isfield(f, 'lossFunction'); f.lossFunction = 'L2'; end
    if smoke; f.iteration = 300; f.TVprefitIteration = 100; end
    if k == 1; fs = gpuDKI.check_set_default(f); fprintf('class defaults: initialLearnRate %g, decayRate %g, iteration %d, transform %s\n', fs.initialLearnRate, fs.decayRate, fs.iteration, fs.parameterTransform); end
    rng(1); gpurng(1); t0 = tic; o = gpuDKI(bval, bvec).estimate(dwi, mask, [], f); tt = toc(t0);
    sc = NaN; if isfield(o, 'TVscale'); sc = o.TVscale; end
    D = o.final.derived; R(end+1) = struct('name', cfg{k,1}, 'D', structfun(@(x) double(gather(x)), rmfield(D, intersect(fieldnames(D), {'L','V1','V2','V3','nonPSD'})), 'UniformOutput', false), 'tt', tt, 'scale', sc); %#ok<AGROW>
    fprintf('%-20s %.1f min (TV scale %s)\n', cfg{k,1}, tt/60, mat2str(sc, 3));
end
% optional: MRtrix dwi2tensor -dkt -constrain (log-linear fit with the same constraints), if environment variable
% GACELLE_MRTRIX_BIN points to an MRtrix bin folder whose dwi2tensor has -constrain (MRtrix >= 3.0.4)
mb = getenv('GACELLE_MRTRIX_BIN');
if ~isempty(mb)
    t = tempname; mkdir(t); i2 = info; i2.ImageSize = size(dwi); i2.Datatype = 'single'; i2.BitsPerPixel = 32;
    niftiwrite(single(dwi), fullfile(t, 'dwi'), i2, 'Compressed', true);
    im = info; im.ImageSize = size(mask); im.PixelDimensions = info.PixelDimensions(1:3); im.Datatype = 'uint8'; im.BitsPerPixel = 8;
    niftiwrite(uint8(mask), fullfile(t, 'mask'), im, 'Compressed', true);
    writematrix(bval(:).' * 1e3, fullfile(t, 'dwi.bval'), 'Delimiter', ' ', 'FileType', 'text'); writematrix(bvec, fullfile(t, 'dwi.bvec'), 'Delimiter', ' ', 'FileType', 'text');
    c = sprintf('cd %s && %s/dwi2tensor -quiet -force -fslgrad dwi.bvec dwi.bval -mask mask.nii.gz -dkt dkt.mif -constrain dwi.nii.gz dt.mif && %s/tensor2metric -quiet -force dt.mif -dkt dkt.mif -mk mk.nii -ak ak.nii -rk rk.nii -fa fa.nii -adc md.nii', t, mb, mb);
    t0 = tic; [st, msg] = system(c); tt = toc(t0);
    if st == 0
        rd = @(n) double(niftiread(fullfile(t, [n '.nii'])));
        Dm = struct('MK', rd('mk'), 'AK', rd('ak'), 'RK', rd('rk'), 'FA', rd('fa'), 'MD', rd('md') * 1e3);
        R(end+1) = struct('name', 'MRtrix -constrain (CPU)', 'D', Dm, 'tt', tt, 'scale', NaN);
        fprintf('%-20s %.1f min\n', 'MRtrix -constrain', tt/60);
    else
        warning('dki_options_figure:mrtrix', 'MRtrix failed (status %d): %s; column skipped.', st, msg);
    end
end
save(fullfile(O, 'dki_options.mat'), 'R', 'mask', 'zr', '-v7.3');
fa = R(2).D.FA; hi = mask & fa > 0.6; wm = mask & fa > 0.3;
fid = fopen(fullfile(O, 'dki_options.txt'), 'w'); pr = @(varargin) cellfun(@(id) fprintf(id, varargin{:}), {1, fid}, 'UniformOutput', false);
pr('voxels with FA > 0.6 (constraint fit): %d\n%-20s | RK < 0 | RK < 0.5 (FA>0.6) | WM (FA > 0.3) medians MK / AK / RK | time\n', nnz(hi), 'fit');
for k = 1:numel(R)
    rk = R(k).D.RK; pr('%-20s | %5.1f %% | %5.1f %%          | %.3f / %.3f / %.3f               | %.1f min\n', R(k).name, 100*mean(rk(hi) < 0), 100*mean(rk(hi) < 0.5), median(R(k).D.MK(wm)), median(R(k).D.AK(wm)), median(rk(wm)), R(k).tt/60);
end
[nhi, z] = max(squeeze(sum(hi, [1 2]))); pr('displayed slice z = %d (%d voxels with FA > 0.6)\n', zr(z), nhi); fclose(fid);
m2 = rot90(mask(:,:,z)); rr = find(any(m2, 2)); cc = find(any(m2, 1)); rr = rr(1)-1:rr(end)+1; cc = cc(1)-1:cc(end)+1;
h2 = rot90(hi(:,:,z)); xc = round(mean(cc)); yc = round(mean(rr)); w = round(0.1*numel(cc));
h2(:, [1:xc-w, xc+w:end]) = false; h2(1:yc, :) = false; [ry, ~] = find(h2);
if isempty(ry); ry = yc + (1:5); end
zr_ = max(1, min(ry)-6):min(size(h2,1), max(ry)+6); zc_ = max(1, xc-22):min(size(h2,2), xc+22);
mt = {'MK', [0 2], rr, cc; 'AK', [0 1.5], rr, cc; 'RK', [0 3], rr, cc; 'RK', [0 3], zr_, zc_};
nc = numel(R); f = figure('Visible','off','Color','w','Position',[0 0 2000 1400]); tl = tiledlayout(5, nc, 'TileSpacing','tight','Padding','compact');
for r = 1:5
    for k = 1:nc
        ax = nexttile(tl);
        if r < 5
            im = rot90(R(k).D.(mt{r,1})(:,:,z) .* mask(:,:,z)); imagesc(im(mt{r,3}, mt{r,4}), mt{r,2}); colormap(ax, gray); lab = [mt{r,1} repmat(' (zoom)', 1, r == 4)];
        else
            im = rot90((R(k).D.RK(:,:,z) - R(2).D.RK(:,:,z)) .* mask(:,:,z)); imagesc(im(zr_, zc_), [-0.5 0.5]); colormap(ax, redblue_(256)); lab = 'RK - RK_{constraint}';
        end
        axis image off;
        if r == 1; title({R(k).name, fmt_time(R(k).tt)}, 'FontSize', 11); end
        if k == 1; text(-0.04, 0.5, lab, 'Units', 'normalized', 'Rotation', 90, 'FontSize', 12, 'FontWeight', 'bold', 'HorizontalAlignment', 'center'); end
        if k == nc; cb = colorbar(ax); cb.FontSize = 10; end
        if r == 3; hold(ax, 'on'); rectangle(ax, 'Position', [zc_(1)-cc(1)+0.5, zr_(1)-rr(1)+0.5, numel(zc_), numel(zr_)], 'EdgeColor', [1 0.6 0], 'LineWidth', 1); end
    end
end
exportgraphics(f, fullfile(O, 'dki_options.png'), 'Resolution', 100);
diary off
end
function c = redblue_(n)
t = linspace(-1, 1, n).'; c = [min(1, 1+t), 1-abs(t), min(1, 1-t)];
end

function s = fmt_time(t)
% fit time for the panel titles: seconds below one minute
if t < 60; s = sprintf('%.0f s', t); else; s = sprintf('%.1f min', t/60); end
end
