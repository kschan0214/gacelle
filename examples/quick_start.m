%% quick_start.m
%
% Quick start (docs: getting_started/quick_start): fit the diffusion tensor to a few slices of the public demo data
% with a GACELLE model class (gpuDTI) on the GPU, and show FA, MD and the direction-encoded colour FA.
%
% Kwok-Shing Chan, kchan2@mgh.harvard.edu
% Date created: 25 November 2026
%
%% 1. add GACELLE to the path
addpath('../../gacelle'); addpath_gacelle;          % path to the 'gacelle' folder
clear;

%% 2. load data: ds006181 (OpenNeuro; downloaded to ~/Downloads/ds006181 if absent), 5 slices
dwi_invivo_dir = fullfile('~/Downloads', 'ds006181');
check_dwi_invivo_demo_data;
P    = fullfile(dwi_invivo_dir, 'derivatives', 'preprocessed_dwi', 'sub-01');
dwi  = niftiread(fullfile(P, 'sub-01_preprocessed_dwi.nii.gz'));                      % [x,y,z,Nvol]
bval = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bval'), 'FileType', 'text') / 1e3;   % s/mm2 -> ms/um2
bvec = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bvec'), 'FileType', 'text');         % [3,Nvol]
BD   = readmatrix(fullfile(P, 'sub-01_preprocessed.diffusionTime'), 'FileType', 'text');    % ms
keep = BD == min(BD) & bval <= 1;                    % one diffusion time, b <= 1 ms/um2 for DTI
z    = round(0.6 * size(dwi, 3)) + (-2:2);           % 5 slices
dwi  = dwi(:, :, z, keep); bval = bval(keep); bvec = bvec(:, keep);
mask = dwi(:, :, :, 1) > 0;                          % [x,y,z]

%% 3. fit: one object per fit; options in 'fitting' (see the model page for all options and defaults)
fitting        = struct('solver', 'askadam', 'lossFunction', 'L2');
out            = gpuDTI(bval, bvec).estimate(dwi, mask, [], fitting);

%% 4. results: out.final holds the maps (out.final.derived: FA, MD, AD, RD, eigenvalues and eigenvectors)
FA = out.final.derived.FA; MD = out.final.derived.MD; V1 = out.final.derived.V1;
s  = 3;                                              % middle slice
figure('Position', [100 100 1200 380]);
subplot(1,3,1); imagesc(rot90(FA(:,:,s)), [0 1]);   axis image off; colormap(gca, gray); colorbar; title('FA');
subplot(1,3,2); imagesc(rot90(MD(:,:,s)), [0 3]);   axis image off; colormap(gca, gray); colorbar; title('MD [\mum^2/ms]');
subplot(1,3,3); imshow(rot90(abs(squeeze(V1(:,:,s,:))) .* FA(:,:,s)));               title('colour FA (V1 \times FA)');
