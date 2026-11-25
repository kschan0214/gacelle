%% demo_gpuDTI_invivo.m
%
% This demo provides an example on the utilisation of gpuDTI.m for parameter estimation with in vivo data: a voxel-wise
% fit of the diffusion tensor to the signal (askadam), with the usual tensor metrics and a direction-encoded colour FA.
%
% Kwok-Shing Chan
% kchan2@mgh.harvard.edu
%
% Date created: 25 November 2026
% Date modified: 25 November 2026 (Demo#2: free-water elimination)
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

%% DTI uses one diffusion time, b = 0 and 0.1 < b <= 1 ms/um2 (above 1 ms/um2 the kurtosis is no longer negligible;
% below 0.1 ms/um2 the perfusion signal adds to the diffusion signal)
bval    = bval / 1e3;                                                                   % ms/um2
idx     = BDELTA == min(BDELTA) & (bval == 0 | (bval > 0.1 & bval <= 1));
dwi     = dwi(:,:,:,idx);
bval    = bval(idx);
bvec    = bvec(:,idx);

%% Demo#1: askadam, voxel-wise least squares
fitting                     = [];
fitting.solver              = 'askadam';
fitting.lossFunction        = 'L2';
% reproducibility
seed = 892396; rng(seed); gpurng(seed);
out = gpuDTI(bval, bvec).estimate(dwi, mask, [], fitting);

%% Demo#2: free-water elimination (two-compartment model of Hoy et al. 2014; needs at least two b > 0 shells)
% The tissue tensor is fitted together with the fraction fw of free water (diffusivity fitting.Diso = 3 um2/ms);
% voxels whose single-tensor MD exceeds fitting.mdreg (2.7 um2/ms) are set to fw = 1 (out_fw.final.derived.freeWaterOnly).
fitting.freeWater           = true;
seed = 892396; rng(seed); gpurng(seed);
out_fw = gpuDTI(bval, bvec).estimate(dwi, mask, [], fitting);

%% plot: tensor metrics (axial slice through the corpus callosum)
T     = out.final.derived;
slice = round(size(mask,3) * 0.6);
mt    = {'FA', [0 1]; 'MD', [0 3]; 'AD', [0 3]; 'RD', [0 3]};
figure('Position', [100 100 1500 330]);
for k = 1:size(mt,1)
    subplot(1, size(mt,1)+1, k); imagesc(rot90(T.(mt{k,1})(:,:,slice)), mt{k,2}); axis image off; colormap gray; colorbar; title(mt{k,1});
end
% direction-encoded colour FA: |V1| (x red, y green, z blue) weighted by FA
cfa = abs(squeeze(T.V1(:,:,slice,:))) .* min(T.FA(:,:,slice), 1);
subplot(1, size(mt,1)+1, size(mt,1)+1); image(rot90(cfa)); axis image off; title('colour FA');

%% plot: single-tensor vs free-water-corrected (tissue) FA and MD, and the free-water fraction
Tf = out_fw.final.derived;
figure('Position', [100 100 1400 330]);
subplot(1,5,1); imagesc(rot90(T.FA(:,:,slice)),  [0 1]); axis image off; colormap gray; colorbar; title('FA, single tensor');
subplot(1,5,2); imagesc(rot90(Tf.FA(:,:,slice)), [0 1]); axis image off; colormap gray; colorbar; title('FA, tissue (free water removed)');
subplot(1,5,3); imagesc(rot90(T.MD(:,:,slice)),  [0 3]); axis image off; colormap gray; colorbar; title('MD, single tensor');
subplot(1,5,4); imagesc(rot90(Tf.MD(:,:,slice)), [0 3]); axis image off; colormap gray; colorbar; title('MD, tissue');
subplot(1,5,5); imagesc(rot90(out_fw.final.fw(:,:,slice)), [0 1]); axis image off; colormap gray; colorbar; title('free-water fraction fw');
