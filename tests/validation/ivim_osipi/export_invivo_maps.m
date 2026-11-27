function export_invivo_maps()
%EXPORT_INVIVO_MAPS writes the maps of model_figure('IVIM', <work>/results/invivo) to IVIM_figure_maps_v7.mat (MATLAB v7,
% readable by scipy) for invivo_osipi.py.
P = bench_paths(); d = fullfile(P.work, 'results', 'invivo');
O = load(fullfile(d, 'IVIM_figure.mat')); G = struct();
for k = 1:numel(O.R)
    G.(sprintf('m%d', k)) = struct('label', O.R(k).label, 'f', O.R(k).maps.f, 'D', O.R(k).maps.D, 'Dstar', O.R(k).maps.Dstar);
end
save(fullfile(d, 'IVIM_figure_maps_v7.mat'), '-struct', 'G', '-v7');
end
