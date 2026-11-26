function D = load_dwi_demo(nslice)
%LOAD_DWI_DEMO public diffusion demo data (ds006181 sub-01; downloaded to ~/Downloads/ds006181 if absent), a slab of
% nslice slices around 0.6 of the volume height. D.dwi [x,y,z,Nvol], D.bval [ms/um2], D.bvec [3,Nvol], D.ldelta and
% D.BDELTA [ms], D.mask, D.voxelSize [mm].
dwi_invivo_dir = fullfile('~/Downloads', 'ds006181'); check_dwi_invivo_demo_data;
P = fullfile(dwi_invivo_dir, 'derivatives', 'preprocessed_dwi', 'sub-01');
f = fullfile(P, 'sub-01_preprocessed_dwi.nii.gz'); dwi = niftiread(f); info = niftiinfo(f);
zc = round(0.6 * size(dwi, 3)); z = zc - floor((nslice-1)/2) + (0:nslice-1);
D.dwi    = dwi(:, :, z, :);
D.bval   = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bval'), 'FileType', 'text') / 1e3;
D.bvec   = readmatrix(fullfile(P, 'sub-01_preprocessed_dwi.bvec'), 'FileType', 'text');
D.ldelta = readmatrix(fullfile(P, 'sub-01_preprocessed.pulseWidth'), 'FileType', 'text');
D.BDELTA = readmatrix(fullfile(P, 'sub-01_preprocessed.diffusionTime'), 'FileType', 'text');
D.mask   = D.dwi(:, :, :, 1) > 0; D.voxelSize = double(info.PixelDimensions(1:3)); D.z = z;
end
