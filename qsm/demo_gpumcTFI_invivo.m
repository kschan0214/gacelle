%% demo_gpumcTFI_invivo.m
%
% This demo provides an example on the utilisation of gpumcTFI.m for QSM on in vivo data: complex multi-echo GRE data
% and the total field map (SEPIA) of the public demo data; the background field is removed internally by gpuPDF
% (extraData.fint), then the susceptibility map is fitted to the multi-echo phase, without and with TV regularisation.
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
gre_invivo_dir = fullfile('~/Downloads','zenodo22666992'); % this is where the data locates, feel free to update this path
check_gre_invivo_demo_data; % check if the demo data exists, if not then download it to gre_invivo_dir

subj_label = 'sub-003';
sess_label = 'ses-mri01';

bids_dir            = fullfile(gre_invivo_dir,'bids');
derivatives_dir     = fullfile(bids_dir,'derivatives');
preproc_dir         = fullfile(derivatives_dir,'preprocessed');
sepia_dir           = fullfile(derivatives_dir,'sepia');

%% Subject info and directories

file_list = dir(fullfile(preproc_dir,subj_label,sess_label,'anat','*_sepia_header.mat'));
flip_angle = zeros(1,numel(file_list));
for kfile = 1:numel(file_list)
    load(fullfile(file_list(kfile).folder,file_list(kfile).name),'FA');
    flip_angle(kfile) = FA;
end
flip_angle = sort(flip_angle,'ascend');

%% only work on FA20
kfa = 3;
FAcurr          = sprintf('%d', flip_angle(kfa));

% general GRE basename
acq_label   = strcat('acq-',['TR50NTE15FA' FAcurr]);
prefix      = strcat(subj_label,'_',sess_label,'_',acq_label);

% magnitude nifti image filename
magn_fn         = dir(fullfile(preproc_dir,subj_label,sess_label,'anat',strcat(prefix,'_*part-mag*_MEGRE_space-withinGRE.nii.gz*')));
phas_fn         = dir(fullfile(preproc_dir,subj_label,sess_label,'anat',strcat(prefix,'_*part-phase*_MEGRE_space-withinGRE.nii.gz*')));
sepia_header_fn = dir(fullfile(preproc_dir,subj_label,sess_label,'anat',strcat(prefix,'_*MEGRE_sepia_header.mat')));

img             = niftiread(fullfile(magn_fn.folder, magn_fn.name)) .*exp(1i*niftiread(fullfile(phas_fn.folder, phas_fn.name)));
sepia_header    = load(fullfile(sepia_header_fn.folder, sepia_header_fn.name));

te = sepia_header.TE;

mask_fn         = dir(fullfile(preproc_dir,subj_label,sess_label,'anat',strcat(subj_label,'*brain_mask*.nii*')));
mask_filename   = fullfile(mask_fn.folder, mask_fn.name);
mask            = niftiread(mask_filename);

% load other data
totalField_fn   = dir(fullfile(sepia_dir,subj_label,sess_label,'anat',strcat('FA',FAcurr),strcat(prefix,'_*fieldmap.nii.gz*')));
totalField      = niftiread(fullfile(totalField_fn.folder, totalField_fn.name)) ;

%% DEMO #1: Linear PDF
weights = sum(abs(img).^2,4);
weights = weights ./max(weights(:));

%% mcTFI: complex multi-echo data + total field (background removal by gpuPDF inside estimate)
objGPU                      = gpumcTFI(sepia_header.voxelSize, sepia_header.B0, sepia_header.B0_dir, te);
extraData                   = [];
extraData.fint              = totalField;               % total field [Hz]: triggers the internal gpuPDF background fit

%% Demo#1: no regularisation
fitting                     = [];
fitting.solver              = 'askadam';
out                         = objGPU.estimate(img, mask, extraData, fitting);

%% Demo#2: morphology-masked TV (lambdaTV is a mean over voxels; recalibrate on your data)
fitting.lambdaTV            = 0.01;
out_tv                      = objGPU.estimate(img, mask, extraData, fitting);

%% plot: susceptibility [ppm] and R2* [1/s], middle slice
slice = round(size(mask, 3) / 2);
figure('Position', [100 100 1100 380]);
subplot(1,3,1); imagesc(rot90(out.final.chi(:,:,slice) .* mask(:,:,slice)), [-0.1 0.1]);    axis image off; colormap gray; colorbar; title('\chi [ppm], no TV');
subplot(1,3,2); imagesc(rot90(out_tv.final.chi(:,:,slice) .* mask(:,:,slice)), [-0.1 0.1]); axis image off; colormap gray; colorbar; title('\chi [ppm], lambdaTV 0.01');
subplot(1,3,3); imagesc(rot90(out.final.R2star(:,:,slice) .* mask(:,:,slice)), [0 50]);     axis image off; colormap gray; colorbar; title('R2* [1/s]');
