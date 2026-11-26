function bench_save(out, pars, mask, tt)
% save the askadam estimate (final, derived metrics if any), the truth and the run time to BENCH_OUT
final = out.final; truth = pars; %#ok<NASGU>
fn = fieldnames(final);
for k = 1:numel(fn); if isnumeric(final.(fn{k})) || isa(final.(fn{k}), 'gpuArray'); final.(fn{k}) = gather(final.(fn{k})); end; end
save(getenv('BENCH_OUT'), 'final', 'truth', 'mask', 'tt', '-v7.3');
fprintf('BENCH saved %s (%.1f s)\n', getenv('BENCH_OUT'), tt);
end
