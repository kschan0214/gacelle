function G = load_gre_demo(nslice, kfa, isComplex)
%LOAD_GRE_DEMO public multi-echo GRE demo data (zenodo 22666992, sub-003; downloaded to ~/Downloads/zenodo22666992 if
% absent), a slab of nslice slices around the middle. kfa: indices of the flip angles (sorted ascending). G.img
% [x,y,z,Necho(,Nfa)] (complex if isComplex), G.te [s], G.tr [s], G.fa [deg], G.b1, G.mask, G.totalField [Hz,
% [x,y,z(,Nfa)]], G.pini [rad], G.header (SEPIA header of the last flip angle).
gre_invivo_dir = fullfile('~/Downloads', 'zenodo22666992'); check_gre_invivo_demo_data;
subj = 'sub-003'; sess = 'ses-mri01'; der = fullfile(gre_invivo_dir, 'bids', 'derivatives');
pre = fullfile(der, 'preprocessed', subj, sess, 'anat'); sep = fullfile(der, 'sepia', subj, sess, 'anat');
fl = dir(fullfile(pre, '*_sepia_header.mat')); fas = zeros(1, numel(fl));
for k = 1:numel(fl); h = load(fullfile(fl(k).folder, fl(k).name), 'FA'); fas(k) = h.FA; end
fas = sort(fas); G.img = []; G.totalField = []; G.fa = fas(kfa);
m = niftiread(fullfile(pre, dir(fullfile(pre, [subj '*brain_mask*.nii*'])).name)) > 0;
zm = find(squeeze(any(any(m, 1), 2))); zc = round(zm(1) + 0.6 * (zm(end) - zm(1)));   % 60% of the brain's height
z = zc - floor((nslice-1)/2) + (0:nslice-1);
for k = kfa
    prefix = sprintf('%s_%s_acq-TR50NTE15FA%d', subj, sess, fas(k));
    mag = niftiread(fullfile(pre, dir(fullfile(pre, [prefix '_*part-mag*_MEGRE_space-withinGRE.nii.gz'])).name));
    img = mag(:, :, z, :);
    if isComplex
        ph = niftiread(fullfile(pre, dir(fullfile(pre, [prefix '_*part-phase*_MEGRE_space-withinGRE.nii.gz'])).name));
        img = double(img) .* exp(1i * double(ph(:, :, z, :)));
        tf = niftiread(fullfile(sep, sprintf('FA%d', fas(k)), dir(fullfile(sep, sprintf('FA%d', fas(k)), [prefix '_*fieldmap.nii.gz'])).name));
        G.totalField = cat(4, G.totalField, double(tf(:, :, z)));
    end
    G.img = cat(5, G.img, img);
    G.header = load(fullfile(pre, dir(fullfile(pre, [prefix '_*MEGRE_sepia_header.mat'])).name));
end
G.te = G.header.TE; G.tr = G.header.TR; G.mask = m(:, :, z); G.z = z;
b1 = niftiread(fullfile(pre, dir(fullfile(pre, '*acq-famp*TB1TFL*space-withinGRE*.nii*')).name));
G.b1 = double(b1(:, :, z)) / 10 / 80;
if isComplex; G.pini = angle(G.img(:, :, :, 1, 1) ./ exp(1i * 2*pi * G.totalField(:, :, :, 1) * G.te(1))); end
end
