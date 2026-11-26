%% demo_gpuMAPMRI_invivo.m
%
% This demo provides examples on the utilisation of gpuMAPMRI.m for parameter estimation with in vivo data: MAP-MRI
% with the Laplacian regulariser (weight by generalised cross-validation), fitted with askadam (default), and with the
% exact positivity constraint ('admm').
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
delta   = readmatrix(fullfile(preproc_dir,'sub-01','sub-01_preprocessed.pulseWidth'),'FileType','text');    % ms
mask    = dwi(:,:,:,1) > 0;                                                             % signal mask

%% MAP-MRI uses one diffusion time: Delta = 13 ms (b = 0 and 8 shells up to 6 ms/um2)
idx     = BDELTA == 13;
dwi     = dwi(:,:,:,idx);
bval    = bval(idx) / 1e3;                                                              % ms/um2
bvec    = bvec(:,idx);
obj     = gpuMAPMRI(bval, bvec, 13, unique(delta(idx)));

%% Demo#1: askadam (default), radial order 6, anisotropic basis, Laplacian weight by GCV
fitting                     = [];
fitting.solver              = 'askadam';
seed = 892396; rng(seed); gpurng(seed);
out = obj.estimate(dwi, mask, [], fitting);

%% Demo#2: exact positivity constraint of the propagator ('admm')
fitting.solver              = 'admm';
out_pos = obj.estimate(dwi, mask, [], fitting);

%% plot: MAP-MRI indices (axial slice)
D = out.final.derived; slice = round(size(mask,3) * 0.6);
mt = {'RTOP', 'RTAP', 'RTPP', 'MSD', 'NG', 'NGperp'};      % RTOP 1/um3, RTAP 1/um2, RTPP 1/um, MSD um2
figure('Position', [100 100 1500 500]);
for k = 1:numel(mt)
    v = sort(D.(mt{k})(out.mask)); clim = [0 v(round(0.99 * numel(v)))];     % display range: 0 to the 99th percentile
    subplot(2, numel(mt), k);             imagesc(rot90(D.(mt{k})(:,:,slice)), clim); axis image off; colormap gray; colorbar; title([mt{k} ', askadam']);
    subplot(2, numel(mt), k + numel(mt)); imagesc(rot90(out_pos.final.derived.(mt{k})(:,:,slice)), clim); axis image off; colormap gray; colorbar; title([mt{k} ', positivity']);
end
