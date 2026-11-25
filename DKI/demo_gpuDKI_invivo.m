%% demo_gpuDKI_invivo.m
%
% This demo provides examples on the utilisation of gpuDKI.m for parameter estimation with in vivo data: a voxel-wise
% fit with the constraint on the apparent diffusivity and kurtosis, and the same fit with spatial total variation (TV)
% regularisation of the kurtosis elements, which removes most of the remaining dark ("black") voxels in the radial
% kurtosis of coherent white matter.
%
% Kwok-Shing Chan
% kchan2@mgh.harvard.edu
%
% Date created: 24 November 2026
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
info    = niftiinfo(fullfile(preproc_dir,'sub-01','sub-01_preprocessed_dwi.nii.gz'));
bval    = readmatrix(fullfile(preproc_dir,'sub-01','sub-01_preprocessed_dwi.bval'),'FileType','text');      % s/mm2
bvec    = readmatrix(fullfile(preproc_dir,'sub-01','sub-01_preprocessed_dwi.bvec'),'FileType','text');      % 3 x Nvol
BDELTA  = readmatrix(fullfile(preproc_dir,'sub-01','sub-01_preprocessed.diffusionTime'),'FileType','text'); % ms
mask    = dwi(:,:,:,1) > 0;                                                             % signal mask

%% DKI uses one diffusion time and b <= 2.5 ms/um2 (the kurtosis expansion holds up to about 3 ms/um2)
bval    = bval / 1e3;                                                                   % ms/um2
idx     = BDELTA == min(BDELTA) & bval <= 2.5;
dwi     = dwi(:,:,:,idx);
bval    = bval(idx);
bvec    = bvec(:,idx);
voxelSize = double(info.PixelDimensions(1:3));                                          % mm

%% Demo#1: askadam, voxel-wise, least squares with the constraint (Dapp >= 0, 0 <= Kapp <= 3/(bmax Dapp))
fitting                     = [];
fitting.solver              = 'askadam';
fitting.lossFunction        = 'L2';
fitting.constraint          = struct('lambda', 1);
% reproducibility
seed = 892396; rng(seed); gpurng(seed);
out_constraint              = gpuDKI(bval, bvec).estimate(dwi, mask, [], fitting);

%% Demo#2: as Demo#1 plus spatial TV of the kurtosis tensor ('joint'), with a normalised lambda
% With fitting.TVnormalise = true, lambda is multiplied by the data-loss scale of a voxel-wise pre-fit (out_tv.TVscale),
% so the same value acts alike for any loss, noise level or protocol. 0.3 removes most of the remaining dark voxels in
% the splenium at a few percent of AK; larger values smooth more and lower AK / raise RK in thin, coherent tracts
% (lambda 1: white-matter AK about -30% on these data).
fitting.lambda              = 0.3;
fitting.regmap              = 'W';
fitting.TVtype              = 'joint';
fitting.TVmode              = '3D';
fitting.voxelSize           = voxelSize;
fitting.TVnormalise         = true;
seed = 892396; rng(seed); gpurng(seed);
out_tv                      = gpuDKI(bval, bvec).estimate(dwi, mask, [], fitting);

%% plot: kurtosis metrics without and with TV (axial slice through the corpus callosum)
D1 = out_constraint.final.derived; D2 = out_tv.final.derived;
slice = round(size(mask,3) * 0.6);
mt = {'MK', [0 2]; 'AK', [0 1.5]; 'RK', [0 3]; 'FA', [0 1]};
figure('Position', [100 100 1200 600]);
for k = 1:size(mt,1)
    subplot(2, size(mt,1), k);               imagesc(rot90(D1.(mt{k,1})(:,:,slice)), mt{k,2}); axis image off; colormap gray; title([mt{k,1} ', constraint']);
    subplot(2, size(mt,1), k + size(mt,1));  imagesc(rot90(D2.(mt{k,1})(:,:,slice)), mt{k,2}); axis image off; colormap gray; title([mt{k,1} ', constraint + TV']);
end
