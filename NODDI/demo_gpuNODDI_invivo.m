%% demo_gpuNODDI_invivo.m
%
% This demo provides examples on the utilisation of gpuNODDI.m for parameter estimation with in vivo data: NODDI fitted
% to the full signal (with the fibre direction), and to the rotational invariants of order 0 and 2 of each shell
% ('rotinv', faster, no fibre direction) with the noise floor of the order-2 invariants modelled.
%
% Kwok-Shing Chan
% kchan2@mgh.harvard.edu
%
% Date created: 25 November 2026
% Date modified:
%
%% add paths
addpath('../../gacelle'); addpath_gacelle; % this is the path to 'gacelle' package
clear;
%% I/O: Load data
dwi_invivo_dir = fullfile('~/Downloads','ds006181'); % this is where the data locates, feel free to update this path
check_dwi_invivo_demo_data; % check if the demo data exists, if not then download it to dwi_invivo_dir
preproc_dir = fullfile(dwi_invivo_dir,'derivatives','preprocessed_dwi');

dwi     = niftiread(fullfile(preproc_dir,'sub-01','sub-01_preprocessed_dwi.nii.gz'));   % full DWI data
bval    = readmatrix(fullfile(preproc_dir,'sub-01','sub-01_preprocessed_dwi.bval'),'FileType','text');      % s/mm2
bvec    = readmatrix(fullfile(preproc_dir,'sub-01','sub-01_preprocessed_dwi.bvec'),'FileType','text');      % 3 x Nvol
BDELTA  = readmatrix(fullfile(preproc_dir,'sub-01','sub-01_preprocessed.diffusionTime'),'FileType','text'); % ms
mask    = dwi(:,:,:,1) > 0;                                                             % signal mask

%% NODDI uses one diffusion time; b = 0 and the shells with b >= 0.3 ms/um2 (the lowest shell, 0.05 ms/um2, carries
% perfusion signal, which NODDI does not model)
bval    = bval / 1e3;                                                                   % ms/um2
idx     = BDELTA == min(BDELTA) & (bval == 0 | bval >= 0.3);
dwi     = dwi(:,:,:,idx);
bval    = bval(idx);
bvec    = bvec(:,idx);
% noise SD for the noise floor of the 'rotinv' fit: here the SD over the b = 0 volumes (data units); the residual of a
% 'full' fit is an alternative
noiseSigma = std(double(dwi(:,:,:,bval == 0)), 0, 4) .* mask;
fprintf('%d volumes (%d at b = 0); median noise SD over the b = 0 volumes %.1f\n', numel(bval), nnz(bval == 0), median(noiseSigma(mask)));

%% Demo#1: askadam, full signal
fitting                     = [];
fitting.solver              = 'askadam';
fitting.lossFunction        = 'L2';
% reproducibility
seed = 892396; rng(seed); gpurng(seed);
out_full = gpuNODDI(bval(:), bvec.').estimate(dwi, mask, [], fitting);

%% Demo#2: askadam, rotational invariants, noise floor of the order-2 invariants from extraData.noiseSigma
fitting.signalType          = 'rotinv';
extraData                   = [];
extraData.noiseSigma        = noiseSigma;
seed = 892396; rng(seed); gpurng(seed);
out_rotinv = gpuNODDI(bval(:), bvec.').estimate(dwi, mask, extraData, fitting);

%% plot: ficvf, ODI and fiso, full vs rotinv (axial slice)
slice = round(size(mask,3) * 0.6);
pn    = {'ficvf', [0 1]; 'ODI', [0 1]; 'fiso', [0 1]};
figure('Position', [100 100 1100 650]);
for k = 1:size(pn,1)
    subplot(2, size(pn,1), k);              imagesc(rot90(out_full.final.(pn{k,1})(:,:,slice)), pn{k,2});   axis image off; colormap gray; colorbar; title([pn{k,1} ', full']);
    subplot(2, size(pn,1), k + size(pn,1)); imagesc(rot90(out_rotinv.final.(pn{k,1})(:,:,slice)), pn{k,2}); axis image off; colormap gray; colorbar; title([pn{k,1} ', rotinv']);
end
