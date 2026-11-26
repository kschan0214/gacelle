function f = bench_fitting(f)
%BENCH_FITTING benchmark settings from the environment (set by run_benchmark): BENCH_PT (parameterTransform), BENCH_LR,
% BENCH_DECAY (initialLearnRate, decayRate), BENCH_IT (iterations; 0 = the demo's), BENCH_START ('default': the class
% starting point), BENCH_NOSTOP ('1': all stopping criteria off), BENCH_MODEL (DKI: 'L2' loss and the constraint).
% Settings that are not given keep the demo / class defaults.
if ~isempty(getenv('BENCH_PT'));    f.parameterTransform = getenv('BENCH_PT'); end
if ~isempty(getenv('BENCH_LR'));    f.initialLearnRate   = str2double(getenv('BENCH_LR')); end
if ~isempty(getenv('BENCH_DECAY')); f.decayRate          = str2double(getenv('BENCH_DECAY')); end
it = str2double(getenv('BENCH_IT')); if it > 0; f.iteration = it; end
if strcmp(getenv('BENCH_START'), 'default'); f.start = 'default'; end
if strcmp(getenv('BENCH_NOSTOP'), '1'); f.tol = 0; f.convergenceValue = -Inf; f.convergenceStepTol = 0; f.convergenceGradTol = 0; end
if strcmp(getenv('BENCH_MODEL'), 'DKI'); f.lossFunction = 'L2'; f.constraint = struct('lambda', 1); end
fprintf('BENCH %s: transform %s, lr %s, decay %s, start %s, iteration %s\n', getenv('BENCH_MODEL'), getenv('BENCH_PT'), getenv('BENCH_LR'), getenv('BENCH_DECAY'), getenv('BENCH_START'), getenv('BENCH_IT'));
end
