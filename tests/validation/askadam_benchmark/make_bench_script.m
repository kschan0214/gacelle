function file = make_bench_script(model, repo, benchDir, scriptDir)
%MAKE_BENCH_SCRIPT copy of a model's noise-propagation demo for the askadam benchmarks: GACELLE and this folder on the
% path, the number of voxels from BENCH_N, bench_fitting() applied to the askadam fitting just before its estimate()
% call, bench_save() and return just after it. Written to scriptDir/bench_<model>.m.
M = benchmark_models(); M = M(strcmp({M.name}, model)); if isempty(M); error('unknown model %s', model); end
L = splitlines(fileread(fullfile(repo, M.demo)));
isEst = ~cellfun(@isempty, regexp(L, '^\s*[\w\[\]~, ]+=\s*[\w().,'' ]*estimate\(', 'once')) & ~startsWith(strtrim(L), '%');
est = find(isEst); k = est(M.estimate);
out = {};
for i = 1:numel(L)
    l = L{i};
    if contains(l, 'addpath_gacelle') && ~startsWith(strtrim(l), '%')
        out{end+1} = sprintf('addpath(''%s''); addpath_gacelle(); addpath(''%s'');', repo, benchDir); continue %#ok<AGROW>
    end
    l = regexprep(l, '^(\s*Nsample\s*=\s*)[12]e3\s*;', '$1str2double(getenv(''BENCH_N''));');
    if M.estimate > 1 && any(i == est(1:M.estimate-1)); out{end+1} = '% (earlier fit skipped by the benchmark)'; continue; end %#ok<AGROW>
    if i == k
        lhs = strtrim(extractBefore(l, '='));
        if contains(l, 'struct(') && ~contains(l, 'fitting')          % inline fitting struct (DKI demo)
            l = strrep(l, 'struct(''solver'',''askadam'')', 'bench_fitting(struct(''solver'',''askadam''))');
        else
            out{end+1} = 'fitting = bench_fitting(fitting);'; %#ok<AGROW>
        end
        out = [out, {'bench_t0 = tic;', l, sprintf('bench_save(%s, pars, mask, toc(bench_t0)); return;', lhs)}]; %#ok<AGROW>
        continue
    end
    out{end+1} = l; %#ok<AGROW>
end
if ~exist(scriptDir, 'dir'); mkdir(scriptDir); end
file = fullfile(scriptDir, ['bench_' model '.m']);
fid = fopen(file, 'w'); fprintf(fid, '%s\n', out{:}); fclose(fid);
end
