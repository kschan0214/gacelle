%% demo_gpuIVIM_invivo.m
%
% This demo provides examples on the utilisation of gpuIVIM.m for parameter estimation with in vivo brain data: the
% OSIPI TF2.4 IVIM brain data set (3T, 15 b-values 0-1000 s/mm2, 6 directions; Zenodo 22959607, CC-BY 4.0), fitted
% with askadam, with MCMC, and with MCMC and a hierarchical (population) prior per tissue (mcmc_bayes, experimental).
%
% Kwok-Shing Chan
% kchan2@mgh.harvard.edu
%
% Date created: 26 November 2026
% Date modified:
%
%% add paths
addpath('../../gacelle'); addpath_gacelle; % this is the path to 'gacelle' package
clear;
%% I/O: Load data
ivim_invivo_dir = fullfile('~/Downloads','OSIPI_TF24_zenodo22959607'); % this is where the data locates, feel free to update this path
check_ivim_invivo_demo_data; % check if the demo data exists, if not then download it to ivim_invivo_dir
brain_dir = fullfile(ivim_invivo_dir,'Data','brain');

dwi     = double(niftiread(fullfile(brain_dir,'brain.nii.gz')));                         % [x,y,z,85]
bval    = readmatrix(fullfile(brain_dir,'brain.bval'),'FileType','text');                % s/mm2
gm      = niftiread(fullfile(brain_dir,'brain_mask_gray_matter.nii.gz')) > 0;
wm      = niftiread(fullfile(brain_dir,'brain_mask_white_matter.nii.gz')) > 0;

%% trace-weighted signal: geometric mean over the 6 directions of each b-value
b       = unique(bval(:)).';                                                            % 15 b-values
y       = zeros([size(dwi,1:3) numel(b)]);
for k = 1:numel(b)
    y(:,:,:,k) = exp(mean(log(max(dwi(:,:,:,bval == b(k)), 1)), 4));
end
b       = b / 1e3;                                                                      % ms/um2

%% a slab of 8 slices (the population prior of mcmc_bayes needs the whole fitted volume in one GPU call)
z       = 25:32;
y       = y(:,:,z,:);
mask    = gm(:,:,z) | wm(:,:,z);                                                        % grey and white matter
labels  = 1*gm(:,:,z) + 2*(wm(:,:,z) & ~gm(:,:,z));                                     % 1 GM, 2 WM

%% Demo#1: askadam; segmented start with the brain b-value cut-off of 0.3 ms/um2 (IVIM consensus, OSIPI TF2.4)
fitting                     = [];
fitting.solver              = 'askadam';
fitting.bThreshold          = 0.3;
seed = 892396; rng(seed); gpurng(seed);
out_askadam                 = gpuIVIM(b).estimate(y, mask, [], fitting);

%% Demo#2: MCMC (adaptive Metropolis-Hastings, 4 chains from dispersed starts); report the posterior median
% (the f posterior is right-skewed); gpuIVIM sets D* >= 3 um2/ms for MCMC unless fitting.lb is given
fitting                     = [];
fitting.solver              = 'mcmc';
fitting.algorithm           = 'MH';
fitting.iteration           = 1e5;
fitting.burnin              = 0.5;
fitting.thinning            = 200;
fitting.repetition          = 4;
fitting.overdisp            = 0.01;
fitting.parameterTransform  = 'sigmoid';
fitting.adaptStepSize       = true;
fitting.adaptCovariance     = true;
fitting.bThreshold          = 0.3;
fitting.metric              = {'median','std'};
seed = 892396; rng(seed); gpurng(seed);
out_mcmc                    = gpuIVIM(b).estimate(y, mask, [], fitting);

%% Demo#3: as Demo#2 with a hierarchical prior on f and D, one population per tissue label (mcmc_bayes, experimental)
fitting.mcmcClass           = 'mcmc_bayes';
fitting.likelihood          = 'marginal_S0noise';
fitting.S0Param             = 'S0';
fitting.prior.hierarchical  = struct('params', {{'f','D'}});                  % D* voxel-wise: its population mean mixes slowly
fitting.iteration           = 5e4;
fitting.thinning            = 100;
extraData                   = [];
extraData.priorLabels       = labels;
seed = 892396; rng(seed); gpurng(seed);
out_bayes                   = gpuIVIM(b).estimate(y, mask, extraData, fitting);

%% plot: f, D and D* (middle slice of the slab)
s = 4; P = {'f', [0 0.3]; 'D', [0 3]; 'Dstar', [0 100]};
O = {out_askadam.final, 'askadam'; out_mcmc.median, 'MCMC (median)'; out_bayes.median, 'mcmc\_bayes, hierarchical (median)'};
figure;
tiledlayout(size(P,1), size(O,1), 'TileSpacing', 'compact');
for p = 1:size(P,1)
    for k = 1:size(O,1)
        nexttile; imshow(rot90(O{k,1}.(P{p,1})(:,:,s) .* mask(:,:,s)), P{p,2}); colorbar;
        if p == 1; title(O{k,2}); end
        if k == 1; ylabel(P{p,1}); end
    end
end
