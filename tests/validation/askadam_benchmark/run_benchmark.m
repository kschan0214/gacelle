function run_benchmark(study, outDir, smoke, models, variant)
%RUN_BENCHMARK askadam benchmarks of the docs pages "Parameter Space Transform" and "Learning Rate".
%
%   run_benchmark('transform', outDir[, smoke, models, variant])      parameterTransform sigmoid / linear / sine
%   run_benchmark('learningrate', outDir[, smoke, models])            initialLearnRate x decayRate
%
% Each model class is fitted with askadam to the phantom of its noise-propagation demo (1000 voxels; smoke: 50) at two
% starts (the demo's and the class default) and several iteration budgets (0 = the demo's). One .mat per fit in outDir
% (estimates, truth, time); analyse with analyse_transform_study / analyse_learning_rate_study. All settings that a study
% does not vary are the class defaults of the GACELLE version that runs it. variant '_nostop' (transform only): all
% stopping criteria off. models: cell of names (default: all of benchmark_models). Long: the learning-rate study is
% 1512 fits (about 7 h on an L40S), the transform study 168.
if nargin < 3; smoke = false; end
if nargin < 5; variant = ''; end
benchDir = fileparts(mfilename('fullpath')); repo = fileparts(fileparts(fileparts(benchDir)));
M = benchmark_models(); if nargin < 4 || isempty(models); models = {M.name}; end
if ~exist(outDir, 'dir'); mkdir(outDir); end
starts = {'demo', 'default'};
switch study
    case 'transform'
        grid = struct('pt', {'sigmoid', 'linear', 'sine'}, 'lr', '', 'dec', '');
        if smoke; budgets = 20; else; budgets = [300 0]; end
        if strcmp(variant, '_nostop'); starts = {'demo'}; if ~smoke; budgets = 0; end; end
    case 'learningrate'
        [LR, DC] = ndgrid([3e-4 1e-3 3e-3 1e-2 3e-2 1e-1], [0 5e-4 2e-3]);
        if smoke; [LR, DC] = ndgrid([1e-3 1e-1], [0 2e-3]); end
        grid = struct('pt', '', 'lr', num2cell(LR(:)), 'dec', num2cell(DC(:)));
        if smoke; budgets = [20 0]; else; budgets = [100 300 0]; end
    otherwise
        error('study must be ''transform'' or ''learningrate''');
end
N = 1000; if smoke; N = 50; end
setenv('BENCH_NOSTOP', num2str(strcmp(variant, '_nostop'))); setenv('BENCH_N', num2str(N));
scriptDir = fullfile(outDir, 'scripts');
here = pwd; back = onCleanup(@() cd(here));
diary(fullfile(outDir, 'run_benchmark.log'));
for m = models
    script = make_bench_script(m{1}, repo, benchDir, scriptDir);
    for st = starts
        for it = budgets
            for g = grid(:).'
                if strcmp(study, 'transform'); tag = g.pt; else; tag = sprintf('lr%g_dec%g', g.lr, g.dec); end
                fo = fullfile(outDir, sprintf('%s_%s_%s_it%d.mat', m{1}, tag, st{1}, it));
                if exist(fo, 'file'); continue; end
                setenv('BENCH_MODEL', m{1}); setenv('BENCH_PT', g.pt); setenv('BENCH_START', st{1}); setenv('BENCH_IT', num2str(it)); setenv('BENCH_OUT', fo);
                setenv('BENCH_LR', num2str(g.lr)); setenv('BENCH_DECAY', num2str(g.dec));
                try
                    run_one(script);
                catch ME
                    fprintf(2, 'BENCH FAILED %s %s %s it%d: %s\n', m{1}, tag, st{1}, it, ME.message);
                end
                close all force;
            end
        end
    end
end
diary off
end
function run_one(script)
[d, n] = fileparts(script); cd(d); evalc(n);   % own workspace (the demos call clear); console output captured
end
