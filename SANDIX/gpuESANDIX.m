classdef gpuESANDIX < handle
% gpuESANDIX: SANDIX with an additional impermeable neurite population (eSANDIX; Olesen et al. 2022)
%
% Signal (rotational invariants l = 0 and optionally l = 2 of each (b, Delta) shell):
%   S/S0 = fs * Ssoma + (1 - fs) * [ fimp * Sstick(b; Da, p2) + (1 - fimp) * SKarger(b, Delta; fa, Da, De, ra, p2) ]
% Ssoma  : impermeable sphere in the Gaussian phase approximation (finite pulse width), intrinsic diffusivity Ds
% Sstick : impermeable sticks (e.g. myelinated axons) with the same diffusivity Da as the exchanging sticks
% SKarger: sticks exchanging with extracellular water, narrow-pulse Karger model (as gpuNEXI)
% fimp is the impermeable-stick fraction of the non-soma signal (fraction of the total: (1 - fs) * fimp).
%
% Reference: Olesen JL, Ostergaard L, Shemesh N, Jespersen SN. Diffusion time dependence, power-law scaling, and
% exchange in gray matter. NeuroImage 2022;251:118976. https://doi.org/10.1016/j.neuroimage.2022.118976
%
% Kwok-Shing Chan @ MGH, kchan2@mgh.harvard.edu
% Date created: 26 November 2026
%
    properties (GetAccess = public, SetAccess = protected)
    % ===== MODEL PARAMETER CONTRACT =====
    % Rs    : soma radius [um]
    % fs    : soma signal fraction
    % fimp  : impermeable-stick fraction of the non-soma signal
    % fa    : neurite fraction of the exchanging (neurite + extracellular) signal
    % Da    : neurite (stick) diffusivity [um2/ms]
    % De    : extracellular diffusivity [um2/ms]
    % ra    : exchange rate from neurites to extracellular space [1/ms]
    % p2    : neurite dispersion index (lmax = 2 only)
    % noise : noise (mcmc only; kept last)
    % modelParams{k} <-> ub(k) <-> lb(k) <-> startPoint(k) <-> step(k); mutate only as a set (updateProperty)
        modelParams     = {'Rs'  ;'fs'  ;'fimp' ;'fa'  ;'Da'  ;'De'   ;'ra'   ;'p2'; 'noise'};
        ub              = [  15  ;   1  ;   1   ;   1  ;   3  ;   3   ;   1   ;  1 ;     0.1];
        lb              = [ 1e-8 ; 1e-8 ; 1e-8  ; 1e-8 ; 1e-8 ; 1e-8  ;1/250  ;1e-8;   0.001];
        startPoint      = [   7  ; 0.15 ; 0.05  ; 0.4  ;   2  ;   1   ; 0.05  ; 0.2;   0.005];
        step            = [  0.5 ; 0.02 ; 0.02  ; 0.05 ; 0.15 ; 0.15  ; 0.005 ;0.05;   0.005];
    end

    properties
        thres_similarity    = 0.1;
        thres_impossible    = 0.1;
        thres_bkg           = 0.01;
        seed                = 48463;    % reproducible dictionary of starting points
        epsilon             = utils.epsilon;
    end

    properties (GetAccess = public, SetAccess = protected)
        b;          % b-value of each shell [ms/um2]
        Delta;      % gradient separation of each shell [ms]
        ldelta;     % gradient pulse width of each shell [ms]
        g;          % sqrt(b / delta^2 / (Delta - delta/3)), for the sphere signal
        Ds;         % intrinsic soma diffusivity [um2/ms]
        Nav;        % number of directions per shell (weights)
    end

    methods

        function this = gpuESANDIX(b, ldelta, BDelta, Ds, Nav)
        % obj = gpuESANDIX(b, ldelta, BDelta, Ds, Nav)
        % b      : b-values [ms/um2] (one per volume, or one per shell)
        % ldelta : gradient pulse width [ms] (scalar or as b)
        % BDelta : gradient separation [ms] (scalar or as b)
        % Ds     : intrinsic soma diffusivity [um2/ms] (default 2, as Olesen et al. 2022)
        % Nav    : number of gradient directions of each entry of b (optional; weights of the shells). Default: the number of
        %          volumes of each shell when b is given per volume (one per shell: equal weights)
            b = double(b(:));
            if any(~isfinite(b)) || any(b < 0)
                error('gpuESANDIX:bval', 'b-values must be finite and non-negative [ms/um2].');
            end
            if max(b) > 100
                error('gpuESANDIX:bval', 'The largest b-value is %g: b must be in ms/um2 (1000 s/mm2 = 1 ms/um2).', max(b));
            end
            if isscalar(ldelta); ldelta = ldelta * ones(size(b)); end
            if isscalar(BDelta); BDelta = BDelta * ones(size(b)); end
            ldelta = double(ldelta(:)); BDelta = double(BDelta(:));
            if nargin < 4 || isempty(Ds); Ds = 2; end

            % shells in the same order as the rotationally invariant signal (DWIutility, (b, Delta))
            [bs, ~, Dels, ~] = DWIutility.unique_shell_keepb0(b, [], BDelta, [], true);
            bs = double(bs(:)); Dels = double(Dels(:)); ds = zeros(size(bs)); nv = ones(size(bs));
            if nargin < 5 || isempty(Nav); Nav = []; elseif isscalar(Nav); Nav = Nav * ones(size(b)); end
            for k = 1:numel(bs)
                idx = abs(b - bs(k)) <= 1e-2 * max(bs(k), 1e-2) & abs(BDelta - Dels(k)) <= 1e-3 * max(Dels(k), 1);
                if bs(k) == 0; idx = b == 0 & abs(BDelta - Dels(k)) <= 1e-3 * max(Dels(k), 1); end
                % weights: Nav of the shell (given per entry of b), or the number of volumes of the shell (full data)
                if isempty(Nav); nv(k) = max(nnz(idx), 1); elseif any(idx); nv(k) = Nav(find(idx, 1)); end
                if bs(k) == 0 || ~any(idx); ds(k) = median(ldelta(b > 0)); continue; end
                d = unique(round(ldelta(idx), 4));
                if numel(d) > 1
                    error('gpuESANDIX:ldelta', 'Shell b = %g, Delta = %g has several pulse widths; one per (b, Delta) shell is supported.', bs(k), Dels(k));
                end
                ds(k) = d;
            end

            this.b      = single(bs);
            this.Delta  = single(Dels);
            this.ldelta = single(ds);
            this.g      = single(sqrt(bs ./ ds.^2 ./ (Dels - ds/3)));
            this.Ds     = single(Ds);
            this.Nav    = nv;
        end

        % parameters depending on the solver and lmax
        function this = updateProperty(this, fitting)
            drop = {};
            if ~strcmpi(fitting.solver,'mcmc'); drop{end+1} = 'noise'; end
            if fitting.lmax == 0;                drop{end+1} = 'p2';    end
            idx = ismember(this.modelParams, drop);
            this.modelParams(idx) = []; this.lb(idx) = []; this.ub(idx) = []; this.startPoint(idx) = []; this.step(idx) = [];
        end

        function display_data_model_info(this)
            disp('================================================');
            disp(['SANDIX with impermeable neurites (' class(this) ')']);
            disp('================================================');
            disp('----------------');
            disp('Data Information');
            disp('----------------');
            fprintf('b-shells (ms/um2)              : [%s] \n',num2str(this.b.',' %.2f'));
            fprintf('Diffusion time Delta (ms)      : [%s] \n',num2str(this.Delta.',' %i'));
            fprintf('Pulse width delta (ms)         : [%s] \n',num2str(this.ldelta.',' %.1f'));
            fprintf('Soma intrinsic diffusivity     : %.2f um2/ms\n', this.Ds);
            fprintf('\n');
        end

        %% higher-level data fitting functions
        function out = estimate(this, data, mask, extradata, fitting, pars0)
        % out = obj.estimate(data, mask, extradata, fitting[, pars0])
        % data      : [x,y,z,Nvol] full DWI (with extradata.bval [ms/um2], .bvec, .BDELTA [ms]) or the rotational
        %             invariants [x,y,z,Nshell*(lmax/2+1)] in the shell order of the object (obj.b, obj.Delta)
        % mask      : [x,y,z]
        % extradata : .bval, .bvec, .BDELTA (full DWI); .noiseSigma (noise SD of one DWI, data units, scalar or [x,y,z]:
        %             fitting.noiseModel = 'ricianmean' or mcmc_bayes Rician likelihoods); .priorLabels (mcmc_bayes)
        % fitting   : see check_set_default; .lmax 0|2, .noiseModel 'none'|'ricianmean', .solver 'askadam'|'mcmc'
        % out       : out.final/.min (askadam) or out.<metric> (mcmc) with Rs, fs, fimp, fa, Da, De, ra, [p2], and the derived
        %             exchange time tex = (1 - fa)/ra [ms]
            this.display_data_model_info;
            fitting = this.check_set_default(fitting);
            [extradata, voxelMaps] = mcmc_bayes.take_voxel_maps(extradata);

            [data, mask, extradata, normMap] = this.prepare_dwi_data(data, mask, extradata, fitting.lmax);
            if strcmpi(fitting.noiseModel, 'ricianmean')
                if isempty(voxelMaps.noiseSigma)
                    error([class(this) ':noiseModel'], 'fitting.noiseModel = ''ricianmean'' needs the noise SD in extradata.noiseSigma (scalar or [x,y,z] map, data units).');
                end
                if isempty(extradata); extradata = struct(); end
                extradata.ricianSigmaNorm = utils.set_nan_inf_zero(double(voxelMaps.noiseSigma) ./ double(normMap));
                if ~isscalar(extradata.ricianSigmaNorm); extradata.ricianSigmaNorm = extradata.ricianSigmaNorm .* mask; end
                voxelMaps.noiseSigma = [];
            end

            if nargin < 6; pars0 = []; end
            data = single(data); mask = mask > 0;
            if ~isempty(pars0); for km = 1:numel(this.modelParams); if isfield(pars0, this.modelParams{km}); pars0.(this.modelParams{km}) = single(pars0.(this.modelParams{km})); end; end; end

            fitting = mcmc_bayes.voxel_maps_to_fitting(fitting, voxelMaps, mask, normMap);
            [seg, NSegment] = utils.find_optimal_segment_3D(this, data, mask, fitting, pars0);
            if strcmpi(fitting.solver,'mcmc') && strcmpi(fitting.mcmcClass,'mcmc_bayes') && NSegment > 1 && mcmc_bayes.needs_single_segment(fitting)
                error([class(this) ':singleSegment'], ...
                    ['The mcmc_bayes prior couples voxels (free hierarchical or MRF) and needs the whole volume in one ' ...
                     'GPU call, but the data were divided into %d partitions. Reduce the volume or use fixed hyperparameters.'], NSegment);
            end

            out = [];
            for kseg = 1:NSegment
                if NSegment > 1; fprintf('Running #Segment = %d/%d \n', kseg, NSegment); disp('------------------------'); end
                fitRange = seg(kseg).fit; ownedRange = seg(kseg).owned;
                [dataSeg, maskSeg, pars0Seg, extradataSeg] = this.slice_segment(data, mask, fitRange, pars0, extradata);
                outSeg = this.fit(dataSeg, maskSeg, mcmc_bayes.slice_voxel_maps(fitting, fitRange, size(mask,1:3)), pars0Seg, extradataSeg);
                outSeg = utils.crop_segment_output(outSeg, seg(kseg));
                out    = utils.restore_segment_structure(out, outSeg, ownedRange, kseg);
            end
            out.mask = mask;

            switch fitting.solver
                case 'askadam'; askadam.save_askadam_output(fitting.outputFilename, out)
                case 'mcmc';    mcmc.save_mcmc_output(fitting.outputFilename, out)
            end
        end

        function out = fit(this, dwi, mask, fitting, pars0, extradata)
        % fit of the rotational invariants [x,y,z,Nshell*(lmax/2+1)] (normalised by the b = 0 signal); see estimate
            dims = size(dwi,1:3);
            if nargin < 3 || isempty(mask); mask = ones(dims,'logical'); end
            if nargin < 4; fitting = struct(); end
            if nargin < 5; pars0 = []; end
            if nargin < 6; extradata = []; end

            fitting             = this.check_set_default(fitting);
            this                = this.updateProperty(fitting);
            fitting.modelParams = this.modelParams;
            if isempty(fitting.ub); fitting.ub = this.ub(1:numel(fitting.modelParams)); end
            if isempty(fitting.lb); fitting.lb = this.lb(1:numel(fitting.modelParams)); end
            if ~isempty(extradata); extradata = utils.struct2gpusingle(extradata); end

            w   = this.compute_optimisation_weights(mask, fitting.lossFunction, fitting.lmax);
            sig = [];
            if strcmpi(fitting.noiseModel, 'ricianmean')
                if isstruct(extradata) && isfield(extradata, 'ricianSigmaNorm')
                    sig = extradata.ricianSigmaNorm;
                    if ~isscalar(sig); sig = utils.reshape_ND2GD(sig, mask); end
                else
                    sig = 0.05;     % memory probe of utils.find_optimal_segment_3D (no extradata): same cost
                end
                sig = gpuArray(single(sig));
                fitting.ricianStartSigma = double(gather(median(sig(:))));
            end
            if isempty(pars0); pars0 = this.determine_x0(dwi, mask, fitting); end

            disp('---------------------------');
            disp(['Rotational invariant model, lmax = ' num2str(fitting.lmax) '; noise model: ' fitting.noiseModel]);
            disp('---------------------------');

            switch fitting.solver
                case 'askadam'
                    out = askadam().optimisation(dwi, mask, w, pars0, fitting, @this.FWD, fitting.lmax, fitting.solver, sig);
                case 'mcmc'
                    fitting.xStepSize = this.step;
                    out = feval(fitting.mcmcClass).optimisation(dwi, mask, w, pars0, fitting, @this.FWD, fitting.lmax, fitting.solver, sig);
            end
            out = gpuESANDIX.add_exchange_time(out, mask, fitting);
            disp('The estimation is completed.');
            reset(gpuDevice)
        end

        %% data preparation
        function w = compute_optimisation_weights(this, mask, lossFunction, lmax)
            dims = size(mask,1:3); l = 0:2:lmax;
            w = zeros([dims numel(this.b)*numel(l)], 'single');
            for kl = 1:(lmax/2+1)
                for kb = 1:numel(this.b)
                    w(:,:,:,(kl-1)*numel(this.b)+kb) = this.Nav(kb) * (2*l(kl)+1);   % inverse noise variance of S_l: var(S_l) = sigma^2 / ((2l+1) N) (high SNR)
                end
            end
            if strcmpi(lossFunction,'l1'); w = sqrt(w); end
            w = w ./ max(w(:));
        end

        function [data, mask, extradata, normMap] = prepare_dwi_data(this, data, mask, extradata, lmax)
            normMap = 1;
            if size(data,4)/(lmax/2+1) > numel(this.b)
                fprintf('Computing rotationally invariant signal...')
                [data,~,~,~,~,normMap] = DWIutility().compute_rotationally_invariant_signal(data, extradata.bval, extradata.bvec, [], extradata.BDELTA, [], lmax);
                fprintf('done.\n');
            elseif size(data,4) < numel(this.b) * (lmax/2+1)
                error('GACELLE:inputMismatch', 'Input has %d volumes but model expects %d. Check lmax or input data.', size(data,4), numel(this.b)*(lmax/2+1));
            end

            Nshells         = numel(this.b);
            dwi_Sl0         = data(:,:,:,1:Nshells);
            mask_impossible = any(abs(dwi_Sl0) > 1 + this.thres_impossible, 4);
            mask_background = dwi_Sl0(:,:,:,1) < this.thres_bkg;
            mask_valid      = ~mask_impossible & ~mask_background;

            % incoherent signal: correlation of each voxel's Sl0 with the median signal (no Statistics Toolbox)
            mask_incoherent = false(size(mask_valid));
            dwi_2D = utils.reshape_ND2GD(dwi_Sl0, mask_valid);
            if size(dwi_2D, 2) > 0 && size(dwi_2D, 1) > 1
                t  = median(dwi_2D, 2, 'omitmissing'); t = (t - mean(t, 'omitmissing')) ./ std(t, 'omitmissing');
                sd = std(dwi_2D, 0, 1);
                v  = (dwi_2D - mean(dwi_2D, 1)) ./ max(sd, eps);
                Rcorr = sum(t .* v, 1) / (size(dwi_2D, 1) - 1); Rcorr(sd < eps) = 0;
                mask_incoherent = utils.reshape_GD2ND(Rcorr, mask_valid) < this.thres_similarity & mask_valid;
                mask_valid      = mask_valid & ~mask_incoherent;
            end

            [data, mask_naninf] = utils.remove_img_naninf(data, mask);
            mask_naninf = max(mask_naninf, [], 4);
            mask_valid  = mask_valid & mask_naninf;

            Nexcluded = sum(mask(:)) - sum(mask_valid(:) & mask(:));
            if Nexcluded > 0
                fprintf('Signal mask updated: %d voxels excluded (%.1f%% of original mask).\n', Nexcluded, 100*Nexcluded/sum(mask(:)));
                fprintf('  NaN/Inf %d, impossible %d, background %d, incoherent %d\n', sum(~mask_naninf(:) & mask(:)), ...
                    sum(mask_impossible(:) & mask(:)), sum(mask_background(:) & mask(:)), sum(mask_incoherent(:) & mask(:)));
                disp('Please use the updated mask (out.mask) in subsequent analysis.');
            end
            mask = mask & mask_valid;
        end

        %% starting points
        function x0 = determine_x0(this, y, mask, fitting)
            disp('---------------'); disp('Starting points'); disp('---------------');
            dims = size(mask,1:3);
            if ischar(fitting.start)
                switch lower(fitting.start)
                    case 'likelihood'
                        sigStart = []; if isfield(fitting, 'ricianStartSigma'); sigStart = fitting.ricianStartSigma; end
                        x0 = this.estimate_prior(y, mask, [], fitting.lmax, sigStart);
                    case 'default'
                        x0 = utils.initialise_x0(dims, this.modelParams, this.startPoint);
                    otherwise
                        error([class(this) ':start'], 'fitting.start must be ''likelihood'', ''default'' or a numeric array.');
                end
            else
                x0 = utils.initialise_x0(dims, this.modelParams, fitting.start(:));
            end
            x0 = askadam.set_boundary(x0, fitting.ub, fitting.lb);
        end

        function pars0 = estimate_prior(this, dwi, mask, Nsample, lmax, sigmaStart)
        % maximum-likelihood starting points from a dictionary of simulated signals (with the Rician floor if sigmaStart)
            rng(this.seed, 'twister'); start = tic;
            disp('Estimate starting points based on likelihood ...')
            if nargin < 4 || isempty(Nsample); Nsample = 1e4; end
            [x_train, S_train] = this.traindata(Nsample, lmax);
            if nargin > 5 && ~isempty(sigmaStart); S_train = utils.rician_mean_smooth(S_train, sigmaStart); end

            dims = size(dwi);
            dwi  = reshape(permute(dwi, [4 1 2 3]), [dims(4), prod(dims(1:3))]);
            ind  = find(mask(:));
            names  = this.modelParams(~strcmpi(this.modelParams, 'noise'));
            Nparam = numel(names);
            pars0_mask = zeros(Nparam, numel(ind));
            for kvol = 1:numel(ind)
                pars0_mask(:,kvol) = this.likelihood(dwi(:,ind(kvol)), x_train, S_train, lmax);
            end
            pars = zeros(Nparam, size(dwi,2)); pars(:,ind) = pars0_mask;
            pars = permute(reshape(pars, [Nparam dims(1:3)]), [2 3 4 1]);

            % CSF-like voxels (apparent D > 1.5 um2/ms at low b): small fractions and exchange
            idx  = gather(this.b) <= max(min(gather(this.b)), 1.1);
            D0   = real(double(this.b(idx)) \ -log(double(dwi(cat(1, idx, false(size(dwi,1) - numel(idx), 1)), :))));
            D0   = max(utils.set_nan_inf_zero(permute(reshape(D0, [size(D0,1) dims(1:3)]), [2 3 4 1])), 0);
            csf  = D0 > 1.5;
            for k = 1:Nparam
                if ismember(names{k}, {'fs','fimp','fa','ra','p2'})
                    tmp = pars(:,:,:,k); tmp(csf) = 0.01 * tmp(csf); pars(:,:,:,k) = tmp;
                end
            end
            fprintf('Starting points estimated. Elapsed time (hh:mm:ss): %s \n', string(duration(0,0,toc(start),'Format','hh:mm:ss')));
            for km = 1:Nparam; pars0.(names{km}) = pars(:,:,:,km); end
            if strcmpi(this.modelParams{end}, 'noise'); pars0.noise = single(ones(size(mask)) * this.startPoint(end)); end
        end

        function [x_train, S_train] = traindata(this, N_samples, lmax)
        % dictionary of random parameter sets (in the order of modelParams without noise) and their signals
            names = this.modelParams(~strcmpi(this.modelParams, 'noise'));
            R = struct('Rs', [2 12], 'fs', [0.02 0.5], 'fimp', [0 0.2], 'fa', [0.05 0.95], 'Da', [1.5 3], 'De', [0.5 1.5], ...
                       'tex', [1 100], 'p2', [0.01 0.99]);
            batch = 1e3; reps = ceil(N_samples / batch);
            x_train = zeros(numel(names), batch, reps); S_train = zeros(numel(this.b)*(lmax/2+1), batch, reps);
            for k = 1:reps
                P = struct();
                for q = 1:numel(names)
                    n = names{q}; if strcmp(n, 'ra'); continue; end
                    P.(n) = R.(n)(1) + diff(R.(n)) * rand(1, batch);
                end
                P.ra = (1 - P.fa) ./ (R.tex(1) + diff(R.tex) * rand(1, batch));
                S = this.FWD(P, lmax, []);
                for q = 1:numel(names); x_train(q,:,k) = P.(names{q}); end
                S_train(:,:,k) = double(gather(S));
            end
        end

        function [pars_best, sse_best] = likelihood(this, S0, x_train, S_train, lmax)
            wt = kron(this.Nav(:), (2*(0:2:lmax)+1)); wt = wt(:);
            S0 = S0(1:numel(this.b)*(floor(lmax/2)+1), :);
            [Nx, ~, reps] = size(x_train); Nv = size(S0, 2);
            pars_best = zeros(Nx, Nv); sse_best = inf(1, Nv);
            for k = 1:reps
                S = S_train(:,:,k);
                for i = 1:Nv
                    S0i = S0(:,i);
                    sse = sum(wt .* (S0i - (S0i'*S) ./ dot(S,S) .* S).^2);
                    [m, j] = min(sse);
                    if m < sse_best(i); sse_best(i) = m; pars_best(:,i) = x_train(:,j,k); end
                end
            end
        end

        function [dataSeg, maskSeg, pars0Seg, extraDataSeg] = slice_segment(this, data, mask, slice, pars0, extraData)
            dataSeg = data(:,:,slice,:,:,:,:,:,:); maskSeg = mask(:,:,slice);
            pars0Seg = [];
            if ~isempty(pars0); for km = 1:numel(this.modelParams); if isfield(pars0, this.modelParams{km}); pars0Seg.(this.modelParams{km}) = pars0.(this.modelParams{km})(:,:,slice); end; end; end
            extraDataSeg = [];
            if ~isempty(extraData)
                fn = fieldnames(extraData);
                for k = 1:numel(fn)
                    v = extraData.(fn{k});
                    if ~isscalar(v) && ndims(v) >= 3 && size(v,3) == size(mask,3); v = v(:,:,slice,:); end
                    extraDataSeg.(fn{k}) = v;
                end
            end
        end

        %% signal
        function s = FWD(this, pars, lmax, solver, sigma)
        % s = FWD(pars, lmax, solver, sigma): [Nshell*(lmax/2+1), Nvoxel(, Nwalker)]; sigma = noise SD (normalised units)
        % for the Rician mean of the spherical mean (noiseModel 'ricianmean'), [] = noiseless
            if nargin < 4 || isempty(solver); solver = []; end
            if nargin < 5; sigma = []; end
            fs = pars.fs;
            fa = max(pars.fa, this.epsilon);
            p2 = []; if lmax == 2; p2 = pars.p2; end

            fimp = pars.fimp;
            Sex   = this.Slmax2(fa, pars.Da, pars.De, pars.ra, p2, solver);     % exchanging neurites + extracellular
            Sst   = this.Sstick(pars.Da, p2, fa, solver);                       % impermeable sticks, same Da
            Ssoma = this.soma_Sl0(pars.Rs, solver);                              % isotropic: no l = 2 term
            if lmax == 2; Ssoma = cat(1, Ssoma, zeros(size(Ssoma), 'like', Ssoma)); end
            s = fs .* Ssoma + (1 - fs) .* (fimp .* Sst + (1 - fimp) .* Sex);

            s = min(s, 1);
            if ~isempty(sigma); s = utils.rician_mean_smooth(s, sigma); end
        end

        function S = soma_Sl0(this, Rs, solver)
        % impermeable sphere, Gaussian phase approximation with finite pulse width (as gpuSANDI 'wide')
            if strcmpi(solver, 'mcmc')
                S = diffusion_sphere_restricted_wide_Sl0_arrayfun(this.ldelta, this.g, this.Delta, Rs, this.Ds);
            else
                S = diffusion_sphere_restricted_wide_Sl0(this.ldelta, this.g, this.Delta, Rs, this.Ds);
            end
        end

        function S = Sstick(this, Da, p2, shapeRef, solver)
        % impermeable sticks: integral of exp(-b Da x^2) (l = 0) and its P2 moment (l = 2) on the trapezoid grid of the
        % Karger signal; computed directly (the Karger form without exchange has sqrt(0) at b = 0: infinite gradient)
            if nargin < 5; solver = []; end
            GDinput = ismatrix(shapeRef);
            bval = permute(this.b, [2 3 4 1]);
            bD   = bval .* Da;
            Nx = 14;
            x  = zeros([ones(1, ndims(bD)), Nx], 'like', bD); x(:) = linspace(0, 1, Nx);
            M  = exp(-bD .* x.^2);
            S  = gacelle_trapz(M, x(:), ndims(x));
            if ~isempty(p2); S = cat(4, S, p2 .* abs(gacelle_trapz(M .* (3*x.^2 - 1)/2, x(:), ndims(x)))); end
            if GDinput
                if isscalar(shapeRef); S = squeeze(S); else; S = squeeze(S).'; end
            elseif strcmp(solver, 'mcmc')
                S = permute(S, [4 2 3 1]);
            end
        end

        function S = Slmax2(this, fa, Da, De, ra, p2, solver)
        % narrow-pulse Karger signal of sticks exchanging with an isotropic compartment (as gpuNEXI), l = 0 (and l = 2)
            if nargin < 7; solver = []; end
            GDinput = ismatrix(fa);
            bval  = permute(this.b, [2 3 4 1]);
            DELTA = permute(this.Delta, [2 3 4 1]);
            Da = bval .* Da; De = bval .* De; ra = DELTA .* ra; re = ra .* fa ./ (1 - fa);
            Nx = 14;    % trapezoidal rule: NRMSE < 0.05% (l = 0), 0.5% (l = 2)
            x  = zeros([ones(1, ndims(re)), Nx], 'like', De); x(:) = linspace(0, 1, Nx);
            if strcmpi(solver, 'mcmc'); M = arrayfun(@SANDIX_M, x, fa, Da, De, ra, re); else; M = gpuESANDIX.M(x, fa, Da, De, ra, re); end
            S = gacelle_trapz(M, x(:), ndims(x));
            if ~isempty(p2)
                if strcmpi(solver, 'mcmc'); Sl2 = gacelle_trapz(arrayfun(@SANDIX_MSl2, M, x), x(:), ndims(x));
                else;                       Sl2 = gacelle_trapz(M .* (3*x.^2 - 1)/2, x(:), ndims(x)); end
                S = cat(4, S, p2 .* abs(Sl2));
            end
            if GDinput
                if isscalar(fa); S = squeeze(S); else; S = squeeze(S).'; end
            elseif strcmp(solver, 'mcmc')
                S = permute(S, [4 2 3 1]);
            end
        end
    end

    methods (Static)
        function M = M(x, fa, Da, d2, r1, r2)
            d1 = Da .* x.^2;
            l1 = (r1 + r2 + d1 + d2)/2;
            l2 = sqrt((r1 - r2 + d1 - d2).^2 + 4*r1.*r2)/2; l2 = max(l2, askadam.epsilon);
            lm = l1 - l2;
            Pp = (fa.*d1 + (1 - fa).*d2 - lm) ./ (l2*2);
            M  = Pp .* exp(-(l1 + l2)) + (1 - Pp) .* exp(-lm);
        end

        function out = add_exchange_time(out, mask, fitting)
        % derived output: exchange time tex = (1 - fa)/ra [ms]; MCMC: from the posterior samples when kept
            tex = @(fa, ra) (1 - fa) ./ max(ra, eps('single'));
            for src = {'final', 'min'}
                if isfield(out, src{1}) && isstruct(out.(src{1})) && all(isfield(out.(src{1}), {'fa','ra'}))
                    out.(src{1}).tex = tex(out.(src{1}).fa, out.(src{1}).ra) .* (out.(src{1}).ra > 0);
                end
            end
            if ~strcmpi(fitting.solver, 'mcmc'); return; end
            metric = cellstr(fitting.metric);
            if isfield(out, 'posterior') && all(isfield(out.posterior, {'fa','ra'}))
                T = tex(double(out.posterior.fa), double(out.posterior.ra)); T = reshape(T, size(T,1), []);
                Ts = sort(T, 2); n = size(Ts, 2); q = @(pp) Ts(:, max(1, min(n, round(pp*n))));
                for km = 1:numel(metric)
                    switch lower(metric{km})
                        case 'mean';   v = mean(T, 2);
                        case 'median'; v = q(0.5);
                        case 'std';    v = std(T, 0, 2);
                        case 'iqr';    v = q(0.75) - q(0.25);
                        otherwise;     continue
                    end
                    if isfield(out, metric{km}); out.(metric{km}).tex = single(utils.reshape_GD2ND(v.', mask)); end
                end
            end
        end

        function fitting2 = check_set_default(fitting)
        % defaults: askadam lr 1e-3, decay 2e-3, regmap 'fa' (as gpuNEXI); lmax 0; start 'likelihood'; noiseModel 'none'
            if ~isfield(fitting,'solver'); fitting.solver = 'askadam'; end
            if strcmpi(fitting.solver,'mcmc')
                fitting2 = mcmc.check_set_default_basic(fitting);
                if ~isfield(fitting,'mcmcClass'); fitting2.mcmcClass = 'mcmc'; end
                fitting2.lossFunction = 'l2';
            else
                fitting2 = askadam.check_set_default_basic(fitting);
                if ~isfield(fitting,'initialLearnRate'); fitting2.initialLearnRate = 1e-3; end
                if ~isfield(fitting,'decayRate');        fitting2.decayRate        = 2e-3; end
                if ~isfield(fitting,'regmap');           fitting2.regmap           = 'fa'; end
                if ~iscell(fitting2.regmap); fitting2.regmap = cellstr(fitting2.regmap); end
            end
            if ~isfield(fitting,'lmax');       fitting2.lmax       = 0;            end
            if ~isfield(fitting,'start');      fitting2.start      = 'likelihood'; end
            if ~ismember(fitting2.lmax, [0 2]); error('gpuESANDIX:lmax', 'fitting.lmax must be 0 or 2.'); end
            if ~isfield(fitting,'noiseModel'); fitting2.noiseModel = 'none';       end
            if ~ismember(lower(fitting2.noiseModel), {'none','ricianmean'})
                error('gpuESANDIX:noiseModel', "fitting.noiseModel must be 'none' or 'ricianmean', got '%s'.", fitting2.noiseModel);
            end
            if strcmpi(fitting2.noiseModel, 'ricianmean')
                if fitting2.lmax ~= 0
                    error('gpuESANDIX:noiseModel', 'fitting.noiseModel = ''ricianmean'' applies to the spherical mean (l = 0) only; use fitting.lmax = 0.');
                end
                if strcmpi(fitting2.solver, 'mcmc') && strcmpi(fitting2.mcmcClass, 'mcmc_bayes') && isfield(fitting, 'likelihood') ...
                        && any(strcmpi(fitting.likelihood, {'rician','gaussian_ricianmean'}))
                    error('gpuESANDIX:noiseModel', 'fitting.noiseModel = ''ricianmean'' and the mcmc_bayes likelihood ''%s'' would both model the noise floor; use one.', fitting.likelihood);
                end
            end
        end
    end
end
