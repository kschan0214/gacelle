function P = bench_paths()
%BENCH_PATHS folders of the IVIM/OSIPI benchmark and GACELLE on the MATLAB path.
%   P.work : results root (environment variable IVIM_BENCH_WORK; default <tempdir>/gacelle_ivim_osipi); outputs in P.work/results
%   P.data : OSIPI TF2.4 data from Zenodo 22959607 (IVIM_BENCH_DATA; default ~/Downloads/OSIPI_TF24_zenodo22959607,
%            downloaded by utils/check_ivim_invivo_demo_data if absent)
here = fileparts(mfilename('fullpath')); repo = fileparts(fileparts(fileparts(here)));
addpath(repo); addpath_gacelle; addpath(fullfile(repo, 'tests', 'validation', 'model_figures'));
P.work = getenv('IVIM_BENCH_WORK'); if isempty(P.work); P.work = fullfile(tempdir, 'gacelle_ivim_osipi'); end
P.data = getenv('IVIM_BENCH_DATA'); if isempty(P.data); P.data = fullfile(getenv('HOME'), 'Downloads', 'OSIPI_TF24_zenodo22959607'); end
ivim_invivo_dir = P.data; check_ivim_invivo_demo_data;
if ~exist(fullfile(P.work, 'results'), 'dir'); mkdir(fullfile(P.work, 'results')); end
end
