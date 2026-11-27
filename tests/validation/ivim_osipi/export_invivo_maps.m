function export_invivo_maps(d)
%EXPORT_INVIVO_MAPS writes the maps of model_figure('IVIM', <work>/results/invivo) to IVIM_figure_maps_v7.mat (MATLAB v7,
% readable by scipy) for invivo_osipi.py. d: folder of the model_figure output (default <work>/results/invivo).
P = bench_paths(); if nargin < 1 || isempty(d); d = fullfile(P.work, 'results', 'invivo'); end
O = load(fullfile(d, 'IVIM_figure.mat')); G = struct();
for k = 1:numel(O.R)
    G.(sprintf('m%d', k)) = struct('label', O.R(k).label, 'f', O.R(k).maps.f, 'D', O.R(k).maps.D, 'Dstar', O.R(k).maps.Dstar);
end
save(fullfile(d, 'IVIM_figure_maps_v7.mat'), '-struct', 'G', '-v7');
end
