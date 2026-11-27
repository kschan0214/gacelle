function D = load_ivim_demo(nslice, ivim_invivo_dir)
%LOAD_IVIM_DEMO OSIPI TF2.4 in vivo brain IVIM data (Zenodo 22959607; downloaded to ~/Downloads/OSIPI_TF24_zenodo22959607
% if absent; or the folder given as second input), a slab of nslice slices around the middle of the volume. D.y [x,y,z,15] trace-weighted signal (geometric
% mean over the 6 directions), D.b [ms/um2], D.mask, D.labels (1 GM, 2 WM); mask = GM | WM, D.z.
if nargin < 2 || isempty(ivim_invivo_dir); ivim_invivo_dir = fullfile('~/Downloads', 'OSIPI_TF24_zenodo22959607'); end
check_ivim_invivo_demo_data;
P = fullfile(ivim_invivo_dir, 'Data', 'brain');
dwi = double(niftiread(fullfile(P, 'brain.nii.gz'))); bval = readmatrix(fullfile(P, 'brain.bval'), 'FileType', 'text');
zc = round(0.5 * size(dwi, 3)); z = zc - floor((nslice-1)/2) + (0:nslice-1);
b = unique(bval(:)).'; D.y = zeros([size(dwi, 1:2) numel(z) numel(b)]);
for k = 1:numel(b); D.y(:, :, :, k) = exp(mean(log(max(dwi(:, :, z, bval == b(k)), 1)), 4)); end
D.b = b / 1e3; D.z = z;

gm = niftiread(fullfile(P, 'brain_mask_gray_matter.nii.gz')) > 0; wm = niftiread(fullfile(P, 'brain_mask_white_matter.nii.gz')) > 0;
D.mask   = gm(:, :, z) | wm(:, :, z);                                     % grey and white matter (masks of the data set)
D.labels = double(1 * gm(:, :, z) + 2 * (wm(:, :, z) & ~gm(:, :, z)));     % 1 GM, 2 WM
end
