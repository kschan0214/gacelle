%% check_ivim_invivo_demo_data.m
% This script will check if the IVIM demo data exist in ivim_invivo_dir (set by the caller).
% If not, it downloads the OSIPI TF2.4 IVIM data (Zenodo record 22959607, CC-BY 4.0, ~260 MB) and unzips them there.
% The in vivo brain data are in <ivim_invivo_dir>/Data/brain.
% Kwok-Shing Chan
% Date create: 26 Nov 2026
%

if exist(fullfile(ivim_invivo_dir, 'Data', 'brain', 'brain.nii.gz'), 'file')
    fprintf('Demo data exists in: %s\n', ivim_invivo_dir);
else
    fprintf('Demo data does not exist in: %s\n', ivim_invivo_dir);
    fprintf('Downloading the OSIPI TF2.4 IVIM data (Zenodo 22959607) to %s\n', ivim_invivo_dir);
    if ~exist(ivim_invivo_dir, 'dir'); mkdir(ivim_invivo_dir); end
    zipFile = fullfile(ivim_invivo_dir, 'OSIPI_TF24_data_phantoms.zip');
    websave(zipFile, 'https://zenodo.org/records/22959607/files/OSIPI_TF24_data_phantoms.zip?download=1', ...
            weboptions('Timeout', 600));
    unzip(zipFile, ivim_invivo_dir);
    disp('Download is completed.');
end
