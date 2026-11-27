function sandix_phantom(outDir, smoke)
%SANDIX_PHANTOM noise-propagation phantom of gpuSANDIX and gpuESANDIX (as the demos): spherical means of the demo
% protocol (Delta 13 and 30 ms, delta 6 ms, ds006181 directions per shell), SNR 50 of one DWI at b = 0, Gaussian noise of
% SD (1/SNR)/sqrt(Ndir) on the spherical mean of each shell; askadam and MCMC (adaptive MH, 2 chains of
% 2e4 iterations, posterior median). Writes sandix_phantom.txt (median relative error, relative RMSE, time), .mat and .png.
%   sandix_phantom(outDir)          1000 voxels
%   sandix_phantom(outDir, true)    smoke test (50 voxels, short chains)
if nargin < 2; smoke = false; end
if ~exist(outDir, 'dir'); mkdir(outDir); end
addpath(fileparts(fileparts(fileparts(fileparts(mfilename('fullpath')))))); addpath_gacelle;
N = 1e3; it = 2e4; if smoke; N = 50; it = 400; end
bval   = [0 0.05 0.35 0.8 1.5 2.4 3.45 4.75 6.0   0 0.2 0.95 2.3 4.25 6.75 9.85 13.5 17.8];
BDELTA = [13*ones(1,9) 30*ones(1,9)]; ldelta = 6; SNR = 50;   % SNR of one DWI at b = 0
Nav    = [42 32 32 32 32 64 64 64 64   54 32 32 32 64 64 64 64 64];   % directions (b = 0: volumes) per shell, as ds006181
MC = struct('solver','mcmc','algorithm','MH','iteration',it,'burnin',0.5,'repetition',2,'parameterTransform','sigmoid', ...
            'adaptStepSize',true,'adaptCovariance',true,'metric',{{'median','iqr'}});
fid = fopen(fullfile(outDir, 'sandix_phantom.txt'), 'w'); R = struct();
figure('Visible','off','Color','w','Position',[0 0 1500 560]); tl = tiledlayout(2, 8, 'TileSpacing', 'compact');
for c = {'gpuSANDIX', 'gpuESANDIX'}
    seed = 23439; rng(seed); gpurng(seed);
    rnd  = @(r) single(rand(1, N) * diff(r) + r(1));
    P    = struct('Rs', rnd([5 12]), 'fs', rnd([0.05 0.3]), 'fa', rnd([0.1 0.8]), 'Da', rnd([1.5 3]), 'De', rnd([0.5 1.5]));
    if strcmp(c{1}, 'gpuESANDIX'); P.fimp = rnd([0 0.15]); end
    P.ra = (1 - P.fa) ./ rnd([2 50]); P.tex = (1 - P.fa) ./ P.ra;
    obj  = feval(c{1}, bval, ldelta, BDELTA, 2, Nav);
    s    = obj.FWD(rmfield(P, 'tex'), 0);
    sig  = 1 ./ (SNR * sqrt(double(obj.Nav)));            % noise SD of the spherical mean per shell (order of obj.b)
    y    = permute(s + randn(size(s)) .* sig, [3 2 4 1]); mask = true(size(y, 1:3));
    rng(seed); gpurng(seed); t0 = tic; [~, oA] = evalc('feval(c{1}, bval, ldelta, BDELTA, 2, Nav).estimate(y, mask, [], struct(''solver'',''askadam'',''lmax'',0))'); tA = toc(t0);
    rng(seed); gpurng(seed); t0 = tic; [~, oM] = evalc('feval(c{1}, bval, ldelta, BDELTA, 2, Nav).estimate(y, mask, [], MC)'); tM = toc(t0);
    fn = setdiff(fieldnames(P), {}, 'stable');
    fprintf(fid, '\n== %s, %d voxels, SNR %d: median relative error / relative RMSE (%%); askadam %.1f s, MCMC %.1f s\n', c{1}, N, SNR, tA, tM);
    for k = 1:numel(fn)
        gt = double(P.(fn{k})(:)); a = double(oA.final.(fn{k})(:)); m = double(oM.median.(fn{k})(:));
        e = @(x) [100*median((x - gt) ./ gt), 100*sqrt(mean(((x - gt) ./ gt).^2))];
        if strcmp(fn{k}, 'fimp'); e = @(x) [median(x - gt), sqrt(mean((x - gt).^2))]; end   % absolute (true values near 0)
        ea = e(a); em = e(m);
        u = ''; if strcmp(fn{k}, 'fimp'); u = ' (absolute)'; end
        fprintf(fid, '  %-5s askadam %+6.3g / %6.3g   MCMC %+6.3g / %6.3g%s\n', fn{k}, ea, em, u);
        if ~strcmp(fn{k}, 'fimp') || strcmp(c{1}, 'gpuESANDIX')
            if strcmp(c{1}, 'gpuSANDIX') || k <= 8
                nexttile; scatter(gt, a, 4, 'filled', 'MarkerFaceAlpha', .3); hold on; scatter(gt, m, 4, 'filled', 'MarkerFaceAlpha', .3);
                plot(xlim, xlim, 'k'); title(sprintf('%s: %s', strrep(c{1}, 'gpu', ''), fn{k}), 'FontSize', 8);
            end
        end
    end
    R.(c{1}) = struct('gt', P, 'askadam', oA.final, 'mcmc', oM.median, 'time', [tA tM]);
end
legend('askadam', 'MCMC (median)', 'Location', 'best'); title(tl, sprintf('SANDIX / eSANDIX phantom, SNR %d', SNR));
exportgraphics(gcf, fullfile(outDir, 'sandix_phantom.png'), 'Resolution', 80); fclose(fid);
save(fullfile(outDir, 'sandix_phantom.mat'), 'R', '-v7.3'); type(fullfile(outDir, 'sandix_phantom.txt'));
end
