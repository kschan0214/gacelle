function model_figure(model, outDir, smoke, opts)
%MODEL_FIGURE in vivo figure of a model page: askadam, MCMC and the model's main option on a few slices of the public
% demo data; maps side by side with the fit times, medians and (MCMC) R-hat.
%
%   model_figure('NODDI', outDir)          3 slices; MCMC: adaptive Metropolis-Hastings, 2 chains of 4e4 iterations
%   model_figure('NODDI', outDir, true)    smoke test: 1 slice, short runs
%   model_figure('NEXI', outDir, false, opts)  convergence check: opts.mcmc overrides MCMC fields (e.g. repetition 4,
%                                          overdisp 0.1 for dispersed starts), opts.nslice, opts.mcmcOnly, opts.tag (file suffix)
%
% Models: R2star, JointR1R2star, GREMWI, MCRMWI, PDF, mcTFI, DTI, NODDI, SANDI, NEXI, AxCaliberSMT, mcmicro, IVIM.
% Optional comparison: NODDI with the UCL NODDI toolbox if environment variable GACELLE_UCL_NODDI points to it. Writes
% <model>_figure.png, <model>_figure.mat (maps, times, R-hat) and <model>_figure.txt to outDir. The figures are short
% demonstrations on a few slices (not converged reference results): MCMC settings are modest, see below.
%
% Kwok-Shing Chan, kchan2@mgh.harvard.edu. Date created: 26 November 2026
if nargin < 3; smoke = false; end
if nargin < 4; opts = struct(); end
if ~exist(outDir, 'dir'); mkdir(outDir); end
addpath(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))); addpath_gacelle;
ns = 3; if smoke; ns = 1; end
if isfield(opts, 'nslice'); ns = opts.nslice; end
MC = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', 4e4, 'burnin', 0.5, 'thinning', 20, 'repetition', 2, ...
            'parameterTransform', 'sigmoid', 'adaptStepSize', true, 'adaptCovariance', true, 'metric', {{'mean', 'std'}});
if smoke; MC.iteration = 400; end
if isfield(opts, 'mcmc'); fn = fieldnames(opts.mcmc); for k = 1:numel(fn); MC.(fn{k}) = opts.mcmc.(fn{k}); end; end
AS = @(varargin) struct('solver', 'askadam', varargin{:});
seed = 892396;
switch model
    % ------------------------------------------------------------------ GRE
    case 'R2star'
        X = load_gre_demo(ns, 1, false); img = X.img;
        fit = @(f) gpuR2starMapping(X.te).estimate(img, X.mask, f);           % estimate(data, mask, fitting)
        runs = {'askadam', AS(); 'askadam, weighted (isWeighted)', AS('isWeighted', true); 'mcmc (mean)', MC};
        show = {'R2star', [0 50]; 'M0', []};
    case 'JointR1R2star'
        X = load_gre_demo(ns, 1:numel(dir(fullfile('~/Downloads/zenodo22666992/bids/derivatives/preprocessed/sub-003/ses-mri01/anat', '*_sepia_header.mat'))), false);
        E = struct('b1', X.b1);
        fit = @(f) gpuJointR1R2starMapping(X.te, X.tr, X.fa).estimate(X.img, X.mask, E, f);
        runs = {'askadam', AS(); 'mcmc (mean)', MC};
        show = {'R1', [0 2]; 'R2star', [0 50]; 'M0', []};
    case 'GREMWI'
        X = load_gre_demo(ns, 3, true); P = mwi_params(X);
        E = struct('freqBKG', X.totalField / (gpuGREMWI.gyro * P.B0), 'pini', X.pini);
        fit = @(f) gpuGREMWI(X.te, P).estimate(X.img, X.mask, E, f);
        runs = {'askadam', AS(); 'askadam + 3D TV on MWF (lambda 1e-3)', AS('lambda', 1e-3, 'TVmode', '3D', 'voxelSize', X.header.voxelSize); 'mcmc (mean)', MC};
        show = {'MWF', [0 0.2]; 'R2sMW', [0 300]; 'R2sIW', [0 30]};
    case 'MCRMWI'
        X = load_gre_demo(ns, 1:5, true); P = mwi_params(X); P.t1_mw = 234e-3;
        E = struct('freqBKG', single(X.totalField / (gpuMCRMWI.gyro * P.B0)), 'pini', single(X.pini), 'b1', single(X.b1));
        fit = @(f) gpuMCRMWI(X.te, X.tr, X.fa, P).estimate(X.img, X.mask, E, f);
        runs = {'askadam', AS(); 'askadam, no exchange (isFitExchange = false)', AS('isFitExchange', false); 'mcmc (mean)', MC};
        show = {'MWF', [0 0.2]; 'R1IEW', [0 1.5]; 'kIEWM', [0 10]};
    case 'PDF'
        X = load_gre_demo(max(ns, 16), 3, true);                               % PDF needs a thicker slab (dipole field)
        w = sum(abs(X.img).^2, 4); E = struct('weights', w ./ max(w(:)));
        h = X.header; fit = @(f) gpuPDF(h.voxelSize, h.B0, h.B0_dir, h.delta_TE).estimate(X.totalField, X.mask, E, f);
        runs = {'askadam', AS()};
        show = {'backgroundField', [-60 60]; 'localField', [-15 15]};
    case 'mcTFI'
        X = load_gre_demo(max(ns, 16), 3, true); h = X.header;                  % thick slab for the dipole field
        fit = @(f) gpumcTFI(h.voxelSize, h.B0, h.B0_dir, X.te).estimate(X.img, X.mask, struct('fint', X.totalField), f);
        runs = {'askadam, no TV', AS(); 'askadam, lambdaTV 0.01', AS('lambdaTV', 0.01)};
        show = {'chi', [-0.1 0.1]; 'R2star', [0 50]};
    % ------------------------------------------------------------------ diffusion
    case 'DTI'
        X = load_dwi_demo(ns); k = X.BDELTA == min(X.BDELTA) & (X.bval == 0 | (X.bval > 0.1 & X.bval <= 1));
        fit = @(f) gpuDTI(X.bval(k), X.bvec(:, k)).estimate(X.dwi(:, :, :, k), X.mask, [], f);
        runs = {'askadam (L2)', AS('lossFunction', 'L2'); 'askadam, free water', AS('lossFunction', 'L2', 'freeWater', true); 'mcmc (mean)', MC};
        show = {'FA', [0 1]; 'MD', [0 3]; 'fw', [0 1]};
    case 'NODDI'
        X = load_dwi_demo(ns); k = X.BDELTA == min(X.BDELTA) & (X.bval == 0 | X.bval >= 0.3);
        y = X.dwi(:, :, :, k); b = X.bval(k); g = X.bvec(:, k);
        noise = std(double(y(:, :, :, b == 0)), 0, 4) .* X.mask;
        fit = @(f) noddi_fit(f, b, g, y, X.mask, noise);
        runs = {'askadam, full signal', AS('lossFunction', 'L2'); 'askadam, rotational invariants', AS('lossFunction', 'L2', 'signalType', 'rotinv'); 'mcmc (mean)', MC};
        if ~isempty(getenv('GACELLE_UCL_NODDI')); runs(end+1, :) = {'UCL NODDI toolbox (CPU, 24 workers)', struct('solver', 'ucl')}; end
        show = {'ficvf', [0 1]; 'ODI', [0 1]; 'fiso', [0 1]};
    case 'SANDI'
        X = load_dwi_demo(ns); k = X.BDELTA == min(X.BDELTA); [y, E] = dwi_sub(X, k);
        fitS = @(Ds, f) gpuSANDI(X.bval(k), X.ldelta(k), X.BDELTA(k), Ds).estimate(y, X.mask, E, f);
        fit = @(f) fitS(3 - (isfield(f, 'model') && strcmp(f.model, 'clinical')), f);   % clinical: Ds = 2
        runs = {'askadam, standard', AS(); 'askadam, clinical', AS('model', 'clinical'); 'mcmc (mean), standard', MC};
        show = {'fs', [0 0.6]; 'Rs', [0 12]; 'f', [0 1]};
    case 'NEXI'
        X = load_dwi_demo(ns); k = X.bval == 0 | X.bval > 2; [y, E] = dwi_sub(X, k);
        E.noiseSigma = mppca_b0_noise(X);                                        % noise map: MP-PCA on the b = 0 volumes
        fit = @(f) gpuNEXI(X.bval(k), X.BDELTA(k)).estimate(y, X.mask, E, f);
        runs = {'askadam', AS(); 'askadam, ricianmean', AS('noiseModel', 'ricianmean'); 'mcmc (mean)', MC};
        show = {'fa', [0 1]; 'ra', [0 0.2]; 'Da', [0 3]; 'De', [0 3]; 'tex', [0 60]};
    case 'AxCaliberSMT'
        X = load_dwi_demo(ns); k = true(size(X.bval)); [y, E] = dwi_sub(X, k);
        fit = @(f) gpuAxCaliberSMT(X.bval, X.ldelta, X.BDELTA, 1.7, 1.7, 1.7, 3).estimate(y, X.mask, E, f);
        runs = {'askadam', AS(); 'askadam + 3D TV', AS('regmap', {{'a', 'f'}}, 'lambda', {{1e-5, 1e-4}}, 'TVmode', '3D', 'voxelSize', X.voxelSize); 'mcmc (mean)', MC};
        show = {'a', [0 6]; 'f', [0 1]; 'fcsf', [0 0.5]};
    case 'IVIM'
        % OSIPI TF2.4 in vivo brain data (Zenodo 22959607); trace-weighted signal, b-value cut-off 0.3 ms/um2 for the start
        X = load_ivim_demo(ns); BH = MC; BH.bThreshold = 0.3; BH.mcmcClass = 'mcmc_bayes'; BH.likelihood = 'marginal_S0noise';
        BH.S0Param = 'S0'; BH.prior.hierarchical = struct('params', {{'f', 'D'}}); MC.bThreshold = 0.3;
        MC.metric = {'median', 'std'}; BH.metric = {'median', 'std'};   % posterior median: the f posterior is right-skewed
        fit = @(f) gpuIVIM(X.b).estimate(X.y, X.mask, ivim_extra(f, X), f);
        runs = {'askadam', AS('bThreshold', 0.3); 'mcmc (median)', MC; 'mcmc_bayes, hier. f, D (median)', BH};
        show = {'f', [0 0.3]; 'D', [0 3]; 'Dstar', [0 100]};
    case 'mcmicro'
        X = load_dwi_demo(ns); k = X.BDELTA == min(X.BDELTA); [y, E] = dwi_sub(X, k);
        fit = @(f) gpumcmicro(X.bval(k)).estimate(y, X.mask, E, f);
        runs = {'askadam', AS(); 'mcmc (mean)', MC};
        show = {'f', [0 1]; 'D', [0 3]};
    otherwise
        error('model_figure: unknown model %s', model);
end
if isfield(opts, 'mcmcOnly') && opts.mcmcOnly; runs = runs(cellfun(@(f) strcmp(f.solver, 'mcmc'), runs(:,2)), :); end
tag = ''; if isfield(opts, 'tag'); tag = opts.tag; end; model = [model tag];   % file name suffix
if smoke; for r = 1:size(runs, 1); if strcmp(runs{r,2}.solver, 'askadam'); runs{r,2}.iteration = 100; end; end; end
diary(fullfile(outDir, [model '_figure.log']));
R = struct('label', runs(:,1), 'maps', [], 'tt', 0, 'rhat', NaN);
for r = 1:size(runs, 1)
    rng(seed); gpurng(seed); t0 = tic; [~, out] = evalc('fit(runs{r,2})'); R(r).tt = toc(t0);
    src = 'final'; if strcmp(runs{r,2}.solver, 'mcmc'); src = 'mean'; if isfield(runs{r,2}, 'metric') && any(strcmp(runs{r,2}.metric, 'median')); src = 'median'; end; end
    for p = 1:size(show, 1); R(r).maps.(show{p,1}) = getmap(out, src, show{p,1}); end
    if isfield(out, 'diagnostics') && isfield(out.diagnostics, 'rhat')
        rh = struct2cell(out.diagnostics.rhat); rh = rh(cellfun(@isnumeric, rh)); mk = X.mask; rh = cellfun(@(x) median(x(mk & isfinite(x))), rh);
        R(r).rhat = max(rh);
    end
    fprintf('%-34s %7.1f s\n', R(r).label, R(r).tt);
end
mask = X.mask; save(fullfile(outDir, [model '_figure.mat']), 'R', 'mask', 'show', '-v7.3');
% table: medians in the mask
fid = fopen(fullfile(outDir, [model '_figure.txt']), 'w'); pr = @(varargin) cellfun(@(id) fprintf(id, varargin{:}), {1, fid}, 'UniformOutput', false);
pr('%s, %d slice(s), %d voxels. Median in the mask; time; MCMC: largest median R-hat over parameters (%d chains, overdisp %g)\n', model, numel(X.z), nnz(mask), MC.repetition, getfield_or(MC, 'overdisp', 0));
for r = 1:numel(R)
    pr('%-34s %7.1f s', R(r).label, R(r).tt);
    for p = 1:size(show, 1); v = R(r).maps.(show{p,1}); if isempty(v); pr('  %s -', show{p,1}); else; pr('  %s %.4g', show{p,1}, median(v(mask & isfinite(v)))); end; end
    if isfinite(R(r).rhat); pr('  | R-hat %.3f', R(r).rhat); end
    pr('\n');
end
fclose(fid);
plot_model_figure(R, mask, show, fullfile(outDir, [model '_figure.png']));
diary off
end

function v = getfield_or(S, f, d)
if isfield(S, f); v = S.(f); else; v = d; end
end

function v = getmap(out, src, name)
v = [];
if ~isfield(out, src); return; end
S = out.(src);
if isfield(S, name); v = double(gather(S.(name))); elseif isfield(S, 'derived') && isfield(S.derived, name); v = double(gather(S.derived.(name))); end
if ~isempty(v); v = v(:, :, :, 1); end
end

function out = noddi_fit(f, b, g, y, mask, noise)
% gpuNODDI, or the UCL NODDI toolbox (Zhang et al. 2012; WatsonSHStickTortIsoV_B0, three-stage fitting, 24 CPU workers)
if ~strcmp(f.solver, 'ucl'); out = gpuNODDI(b(:), g.').estimate(y, mask, struct('noiseSigma', noise), f); return; end
U = getenv('GACELLE_UCL_NODDI'); addpath(genpath(U));
mox = fullfile(fileparts(U), 'MOxUnit');                     % NODDI_erfi calls a MOxUnit helper (qMRLab layout)
if exist(mox, 'dir'); addpath(genpath(mox)); end
t = tempname; writematrix(b(:).' * 1e3, [t '.bval'], 'Delimiter', ' ', 'FileType', 'text'); writematrix(g, [t '.bvec'], 'Delimiter', ' ', 'FileType', 'text');
protocol = FSL2Protocol([t '.bval'], [t '.bvec']); model = MakeModel('WatsonSHStickTortIsoV_B0');
Y = reshape(double(y), [], size(y, 4)); iv = find(mask); Y = Y(iv, :).'; n = numel(iv); ML = zeros(n, 8);
if isempty(gcp('nocreate')); parpool('local', 24); end
pctRunOnAll(sprintf('addpath(genpath(''%s'')); if exist(''%s'', ''dir''); addpath(genpath(''%s'')); end', U, mox, mox));
parfor k = 1:n; [~, ~, ml] = ThreeStageFittingVoxel(Y(:, k), protocol, model); ML(k, :) = ml; end
put = @(v) reshape(accumarray(iv, v, [numel(mask) 1]), size(mask));
out.final.ficvf = put(ML(:, 1)); out.final.fiso = put(ML(:, 4)); out.final.ODI = put(2/pi * atan(1 ./ (10 * ML(:, 3))));
end

function n = mppca_b0_noise(X)
% noise map [x,y,z] of the demo slab: MP-PCA (MRtrix dwidenoise) on the b = 0 volumes of the whole preprocessed volume.
% Needs MRtrix 3; set the environment variable GACELLE_MRTRIX to its bin folder if it is not on the path.
bin = getenv('GACELLE_MRTRIX'); P = fullfile(getenv('HOME'), 'Downloads', 'ds006181', 'derivatives', 'preprocessed_dwi', 'sub-01');
f = fullfile(P, 'sub-01_preprocessed_dwi.nii.gz');
b = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bval'), 'FileType', 'text'); idx = strjoin(string(find(b == 0) - 1), ',');
t = tempname; mkdir(t); c = onCleanup(@() rmdir(t, 's'));
cmd = sprintf('"%s" -quiet "%s" -coord 3 %s "%s" && "%s" -quiet -noise "%s" "%s" "%s"', fullfile(bin, 'mrconvert'), f, idx, ...
    fullfile(t, 'b0.nii'), fullfile(bin, 'dwidenoise'), fullfile(t, 'noise.nii'), fullfile(t, 'b0.nii'), fullfile(t, 'b0_den.nii'));
[s, msg] = system(cmd); if s ~= 0; error('model_figure:mrtrix', 'MRtrix dwidenoise failed (set GACELLE_MRTRIX):\n%s', msg); end
n = double(niftiread(fullfile(t, 'noise.nii'))); n = n(:, :, X.z) .* X.mask;
end

function E = ivim_extra(f, X)
% tissue labels (1 GM, 2 WM, 0 other) for the hierarchical prior of mcmc_bayes; nothing for the other fits
E = []; if isfield(f, 'mcmcClass') && strcmp(f.mcmcClass, 'mcmc_bayes'); E = struct('priorLabels', X.labels); end
end

function [y, E] = dwi_sub(X, k)
y = X.dwi(:, :, :, k); E = struct('bval', X.bval(k), 'bvec', X.bvec(:, k), 'ldelta', X.ldelta(k), 'BDELTA', X.BDELTA(k));
end

function P = mwi_params(X)
% fixed parameters of the myelin water models (as the in vivo demos)
P.B0 = 3; P.rho_mw = 0.36 / 0.86; P.E = 0.02; P.x_i = -0.1; P.x_a = -0.1; P.B0dir = X.header.B0_dir;
end
