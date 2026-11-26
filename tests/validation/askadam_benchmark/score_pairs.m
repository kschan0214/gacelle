function [E, T, names] = score_pairs(model, X)
%SCORE_PAIRS estimate / truth vectors of the scored parameters (derived metrics for DTI and DKI, no angles, no S0)
F = X.final; P = X.truth; E = {}; T = {}; names = {};
switch model
    case 'DTI'
        tm = gpuDTI.tensor_metrics(structfun(@(a) reshape(double(a), [], 1), P, 'UniformOutput', false));
        em = gpuDTI.tensor_metrics(structfun(@(a) reshape(double(a), [], 1), rmfield(F, intersect(fieldnames(F), {'derived','loss','loss_fidelity','loss_reg','resloss','residual','Niteration','memoryUsage'})), 'UniformOutput', false));
        names = {'FA', 'MD'};
    case 'DKI'
        tm = gpuDKI.kurtosis_metrics(structfun(@(a) reshape(double(a), [], 1), P, 'UniformOutput', false));
        em = F.derived; names = {'MK', 'AK', 'RK', 'FA', 'MD'};
    otherwise
        tm = []; em = [];
        names = intersect(fieldnames(P), fieldnames(F), 'stable');
        names = names(~ismember(names, {'theta', 'phi', 'noise', 'S0', 'M0', 'dpini', 'dfreqBKG', 'derived'}));
end
keep = true(size(names)); E = cell(size(names)); T = E;
for j = 1:numel(names)
    if isempty(tm); t = double(P.(names{j})); e = double(gather(F.(names{j}))); else; t = double(tm.(names{j})); e = double(gather(em.(names{j}))); end
    t = t(:); e = e(:);
    if numel(t) ~= numel(e) || range(t) == 0; keep(j) = false; continue; end
    E{j} = e; T{j} = t;
end
names = names(keep); E = E(keep); T = T(keep);
end
