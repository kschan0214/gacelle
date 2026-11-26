classdef gpuNODDI < handle
% Kwok-Shing Chan @ MGH
% kchan2@mgh.harvard.edu
% Date created: 24 November 2026

    properties (GetAccess = public, SetAccess = protected)
    % ===== MODEL PARAMETER CONTRACT =====
    % S0        : signal at b = 0 ('full' only); fitted relative to the mean b = 0 signal, returned in data units
    % ficvf     : intra-neurite (stick) volume fraction of the tissue compartment (NDI)
    % fiso      : isotropic (free water) volume fraction
    % ODI       : orientation dispersion index, ODI = (2/pi) atan(1/kappa) of the Watson distribution
    % theta     : polar angle of the mean fibre direction [rad], frame of the b-vectors        ('full' only)
    % phi       : azimuthal angle of the mean fibre direction [rad]                             ('full' only)
    % noise     : noise (mcmc only)
    % fitting.signalType = 'rotinv' fits the rotational invariants of order 0 and 2 of each shell instead of the
    % signal: S0, theta and phi are then removed from the parameter list (updateProperty).
    %
    % modelParams{k} <-> ub(k) <-> lb(k) <-> startPoint(k) <-> step(k)
    % These five arrays MUST stay the same length and index-aligned.
    % Mutate only as a set, via updateProperty() - never assign into a
    % single element from outside the class, or these will desync.
    %
    % 'noise' is solver-conditional (mcmc only) and is kept LAST so that
    % updateProperty() can strip it by name without hardcoding an index.
        modelParams     = {'S0'; 'ficvf'; 'fiso'; 'ODI'; 'theta'; 'phi'; 'noise'};
        ub              = [   2;       1;      1;  0.99;      pi;    pi;     0.1];
        lb              = [   0;       0;      0;  0.01;       0;   -pi;   0.001];
        startPoint      = [   1;     0.5;    0.1;   0.3;    pi/2;     0;    0.02];
        step            = [0.01;    0.02;   0.02;  0.02;    0.05;  0.05;   0.005];
    end

    properties
    % ===== USER-TUNABLE OPTIONS =====
        thres_bkg   = 0.01;     % voxels whose mean b = 0 signal is below thres_bkg * (99th percentile) are excluded
        epsilon     = utils.epsilon;
    end

    properties (GetAccess = public, SetAccess = protected)
    % ===== ACQUISITION PARAMETERS AND FIXED MODEL CONSTANTS =====
    % Set once in the constructor. Read-only after construction.
        b;          % [Nb,1] b-values [ms/um2]
        g;          % [Nb,3] unit gradient directions (zeros where b = 0)
        dpar;       % intrinsic diffusivity of sticks and extra-neurite space [um2/ms], default 1.7
        diso;       % free-water diffusivity [um2/ms], default 3.0
        lmax  = 16; % highest (even) Legendre order of the dispersed-stick expansion ('full')
        shell;      % [K,1] shell b-values (b > 0) [ms/um2] ('rotinv' measurements: [F0(shell); F2(shell)])
        shellIdx;   % [Nb,1] shell of each volume (0 for b = 0)
        tq;         % [Nq,1] Gauss-Legendre nodes on [0,1] (Watson moments)
        wq;         % [1,Nq] quadrature weights
        Pq;         % [NL,Nq] weights x P_l(tq), l = 0,2,...,lmax
        Cic;        % [Nb,NL] (2l+1)/2 int_{-1}^{1} exp(-b dpar t^2) P_l(t) dt (dispersed sticks, 'full')
        Kri;        % [K,2] int_0^1 exp(-b dpar t^2) P_l(t) dt, l = 0, 2 (sticks, 'rotinv')
        te;         % [Ne,1] nodes for the extra-neurite invariants ('rotinv')
        riVar;      % [2K,1] noise variance of each invariant per unit DWI noise variance (F0 of the K shells, then F2)
        riFloor;    % [K,1] noise floor of F2^2 per unit DWI noise variance: tr([(Y'Y)^-1]_2) / (4 pi 5)
        Pe;         % [2,Ne] weights x P_l(te), l = 0, 2
    end

    methods

        % constructor
        function this = gpuNODDI(b, bvec, varargin)
        % Neurite orientation dispersion and density imaging (NODDI), Watson model
        %   S = S0 [ (1-fiso) ( ficvf E_ic + (1-ficvf) E_ec ) + fiso exp(-b diso) ]
        %   E_ic : sticks (diffusivity dpar) dispersed by a Watson distribution about (theta, phi)
        %   E_ec : extra-neurite tensor averaged over the same Watson distribution, perpendicular diffusivity
        %          dpar (1 - ficvf) (tortuosity), as in the original NODDI
        % Zhang H, Schneider T, Wheeler-Kingshott CA, Alexander DC. NODDI: practical in vivo neurite orientation
        % dispersion and density imaging of the human brain. NeuroImage 2012;61:1000-1016.
        % DOI: 10.1016/j.neuroimage.2012.03.072
        %
        % obj = gpuNODDI(b, bvec[, 'dpar', 1.7, 'diso', 3.0, 'shellTol', 0.05])
        %       input:
        %           - b    : b-value of each volume of the data, in the same order [ms/um2] (1000 s/mm2 = 1 ms/um2)
        %           - bvec : gradient directions [3,Nb] (or [Nb,3]) in the image frame of the data (e.g. FSL bvecs)
        %           - 'dpar', 'diso' : fixed diffusivities [um2/ms]
        %           - 'shellTol' : b-values within shellTol [ms/um2] form one shell (fitting.signalType = 'rotinv')
        %
        %  Authors:
        %  Kwok-Shing Chan (kchan2@mgh.harvard.edu)
        %
            p = inputParser;
            addParameter(p, 'dpar', 1.7, @(x) isscalar(x) && x > 0 && x < 5);
            addParameter(p, 'diso', 3.0, @(x) isscalar(x) && x > 0 && x < 5);
            addParameter(p, 'shellTol', 0.05, @(x) isscalar(x) && x > 0);
            parse(p, varargin{:});

            b = double(b(:));
            if any(b < 0) || ~all(isfinite(b))
                error('gpuNODDI:bval', 'b-values must be finite and non-negative [ms/um2].');
            end
            if max(b) > 20
                error('gpuNODDI:bval', ['The largest b-value is %g: b must be in ms/um2 (1000 s/mm2 = 1 ms/um2). ' ...
                                        'Divide b in s/mm2 by 1000.'], max(b));
            end
            if size(bvec,2) ~= 3 && size(bvec,1) == 3; bvec = bvec.'; end
            if ~isequal(size(bvec), [numel(b) 3])
                error('gpuNODDI:bvec', 'bvec must be [3,Nb] or [Nb,3] with Nb = numel(b) = %d.', numel(b));
            end
            g = double(bvec);
            nrm = vecnorm(g, 2, 2); g(nrm > 0, :) = g(nrm > 0, :) ./ nrm(nrm > 0); g(b == 0, :) = 0;
            if nnz(b > 0) < 6 || rank(g(b > 0, :)) < 3
                error('gpuNODDI:design', 'NODDI needs diffusion-weighted volumes along at least 3 non-coplanar directions.');
            end
            if ~any(b <= p.Results.shellTol)
                warning('gpuNODDI:noB0', 'No b = 0 volume: the data are normalised by the lowest-b signal (and ''rotinv'' is not available).');
            end

            this.b      = single(b);
            this.g      = single(g);
            this.dpar   = p.Results.dpar;
            this.diso   = p.Results.diso;

            % shells (for 'rotinv'): cluster the b-values; b <= shellTol is b = 0
            idx = zeros(numel(b), 1); sh = [];
            [bs, o] = sort(b);
            for k = 1:numel(bs)
                if bs(k) <= p.Results.shellTol; continue; end
                if isempty(sh) || bs(k) - sh(end) > p.Results.shellTol; sh(end+1) = bs(k); end %#ok<AGROW>
                idx(o(k)) = numel(sh);
            end
            for k = 1:numel(sh); sh(k) = mean(b(idx == k)); end
            this.shell = single(sh(:)); this.shellIdx = idx;

            % Watson moments: Gauss-Legendre quadrature on [0,1] (the Watson density and P_l, l even, are even)
            [t, w]      = gpuNODDI.gauss_legendre(96);
            L           = 0:2:this.lmax;
            this.tq     = single(t);
            this.wq     = single(w(:).');
            this.Pq     = single(w(:).' .* gpuNODDI.legendre_even(t(:).', this.lmax));       % [NL,Nq]
            % dispersed-stick kernel, high-order quadrature: (2l+1)/2 * int_{-1}^{1} exp(-b dpar t^2) P_l(t) dt
            [t2, w2]    = gpuNODDI.gauss_legendre(400);
            P2          = gpuNODDI.legendre_even(t2(:).', this.lmax);
            K           = (2 * exp(-b * this.dpar .* t2(:).'.^2) .* w2(:).') * P2.';           % [Nb,NL]
            this.Cic    = single((2*L + 1) / 2 .* K);
            this.Kri    = single((exp(-double(sh(:)) * this.dpar .* t2(:).'.^2) .* w2(:).') * P2(1:2,:).');   % [K,2]
            [te, we]    = gpuNODDI.gauss_legendre(24);
            this.te     = single(te);
            this.Pe     = single(we(:).' .* gpuNODDI.legendre_even(te(:).', 2));
            % noise of the invariants (high SNR: the noise of a norm is its projection on the signal direction, here
            % orientation-averaged): Var(F_l) = sigma^2 mean_m[(Y'Y)^-1]_lm / (4 pi (2l+1)); the floor of F2^2 is
            % sigma^2 tr([(Y'Y)^-1]_2) / (4 pi 5). For N uniform directions Var(F0) = sigma^2/N, Var(F2) = sigma^2/(5N),
            % floor sigma^2/N.
            K = numel(sh); v0 = NaN(K,1); v2 = NaN(K,1); fl = NaN(K,1);
            for k = 1:K
                if nnz(idx == k) < 6; continue; end
                [B, lidx] = this.shell_design(k); C = diag(pinv(B' * B));
                v0(k) = C(lidx == 0) / (4*pi); v2(k) = mean(C(lidx == 2)) / (20*pi); fl(k) = sum(C(lidx == 2)) / (20*pi);
            end
            this.riVar = [v0; v2]; this.riFloor = fl;
        end

        % update properties according to the solver and the signal type
        function this = updateProperty(this, fitting)
            drop = {};
            if ~strcmpi(fitting.solver,'mcmc');          drop{end+1} = 'noise'; end
            if strcmpi(fitting.signalType, 'rotinv');     drop = [drop, {'S0', 'theta', 'phi'}]; end
            idx = find(ismember(this.modelParams, drop));
            this.modelParams(idx)       = [];
            this.lb(idx)                = [];
            this.ub(idx)                = [];
            this.startPoint(idx)        = [];
            this.step(idx)              = [];
        end

        % display some info about the input data and model parameters
        function display_data_model_info(this, fitting)
            disp('================================================');
            disp('NODDI (Watson): dispersed sticks + extra-neurite tensor + free water');
            disp('================================================');
            fprintf('b-values (ms/um2)              : [%s] \n', num2str(unique(round(this.b.', 3)), ' %.3f'));
            fprintf('Number of volumes              : %d (%d with b > 0)\n', numel(this.b), nnz(this.b > 0));
            fprintf('Fixed diffusivities (um2/ms)   : dpar %.2f, diso %.2f\n', this.dpar, this.diso);
            if nargin > 1; fprintf('Signal type                    : %s\n', fitting.signalType); end
        end

        %% higher-level data fitting functions

        % wrapper of 'fit': memory management (segments) and data normalisation (or invariants)
        function  [out] = estimate(this, data, mask, extraData, fitting, pars0)
        % Input
        % -----------
        % data      : 4D DWI, [x,y,z,dwi], one volume per entry of b / bvec, same order; real-valued
        % mask      : 3D signal mask, [x,y,z]
        % extradata : not used, kept for the common interface ([] is fine; extraData.noiseSigma / .priorLabels for
        %             mcmc_bayes)
        % fitting   : fitting algorithm parameters
        %   .solver         : 'askadam' (default) | 'mcmc'
        %   .signalType     : 'full' (default): the signal, with S0 and the fibre direction (theta, phi);
        %                     'rotinv': the rotational invariants of order 0 and 2 of each shell (computed here,
        %                     normalised by the mean b = 0 signal); fits ficvf, fiso, ODI only (no direction).
        %                     The order-0 invariant is the spherical mean; ODI needs the order-2 one.
        %   .rotinvWeights  : ('rotinv') 'inverseVariance' (default): each invariant weighted by its noise variance
        %                     (1/var for L2 and mcmc, 1/SD for L1): Var(F_l) = sigma^2 [c_l + F_l^2/Nb0], c_l =
        %                     mean_m[(Y'Y)^-1]_lm / (4 pi (2l+1)) from the directions of its shell (1/N for F0, 1/(5N) for
        %                     F2 with N uniform directions), F_l^2/Nb0 from the b = 0 normalisation | 'uniform'
        %   extraData.noiseSigma : ('rotinv', askadam) DWI noise SD in data units, scalar or [x,y,z]: the model of F2
        %                     becomes sqrt(F2^2 + floor), floor = sigma^2 tr([(Y'Y)^-1]_2) / (20 pi) (sigma^2/N, uniform)
        %   .parameterTransform : askadam bound handling, default 'linear' here (rescale and clamp): with askadam's
        %                     'sigmoid' the gradient vanishes near a bound, and fractions near 0 (fiso) converge slowly
        %   .start          : 'prior' (default: grid search over ficvf, ODI, fiso; 'full' also the fibre direction
        %                     of a log-linear DTI fit) | 'default' | 1xM array
        %   .priorGrid      : ('full', start 'prior') signal used by the grid search: 'rotinv' (default; the order-0
        %                     and order-2 invariants of each shell, one forward call for the whole grid, much faster;
        %                     falls back to 'full' without b = 0 volumes or with < 6 directions in a shell) | 'full'
        %                     (the signal with the DTI fibre direction of each voxel)
        %   .tol            : askadam stop when the loss is below tol; default 0 here (the normalised L2 loss can
        %                     be below askadam's generic 1e-3 from the start)
        % pars0     : structure of starting points, one field per model parameter (optional)
        %
        % Output
        % -----------
        % out       : output structure
        %   .signalScale : 3D map, mean b = 0 signal used to normalise the data; S0 is returned in data units
        %                  (the fitted relative S0 times signalScale), for every estimate and the mcmc posterior
        %   .mask        : final signal mask
        %   .<estimate>.kappa (and 'full': .fibreDir [x,y,z,3]) of each point estimate
        %   .invariants, .shell ('rotinv'): [x,y,z,2K] F0 then F2 of the K shells, and the shell b-values
        %
            if nargin < 4; extraData    = []; end
            if nargin < 5; fitting      = struct(); end
            fitting = this.check_set_default(fitting);
            this.display_data_model_info(fitting);
            [extraData, voxelMaps] = mcmc_bayes.take_voxel_maps(extraData);
            if nargin < 6; pars0        = []; end

            if size(data,4) ~= numel(this.b)
                error('gpuNODDI:dataSize', 'The data have %d volumes but the object has %d b-values.', size(data,4), numel(this.b));
            end
            if ~isreal(data)
                error('gpuNODDI:complexData', 'The data must be real-valued (magnitude, or phase-corrected real).');
            end

            mask = mask > 0;
            if strcmpi(fitting.signalType, 'rotinv')
                this.check_rotinv_design();
                [data, signalScale, mask] = this.invariants(data, mask);
            else
                [data, mask, signalScale] = this.prepare_data(single(data), mask);
            end
            if ~isempty(pars0); for km = 1:numel(this.modelParams); if isfield(pars0, this.modelParams{km}); pars0.(this.modelParams{km}) = single(pars0.(this.modelParams{km})); end; end; end

            % 'rotinv' + askadam: extraData.noiseSigma (DWI noise, data units, scalar or [x,y,z]) models the noise floor of F2
            if strcmpi(fitting.signalType, 'rotinv') && strcmpi(fitting.solver, 'askadam') && ~isempty(voxelMaps.noiseSigma)
                fitting.rotinvSigma = single(voxelMaps.noiseSigma) ./ max(signalScale, eps('single'));   % relative to the b = 0 signal
                fitting.rotinvSigma(~mask) = 0; voxelMaps.noiseSigma = [];
                fprintf('Noise floor of the order-2 invariants modelled (extraData.noiseSigma).\n');
            end
            fitting = mcmc_bayes.voxel_maps_to_fitting(fitting, voxelMaps, mask, signalScale);
            [seg,NSegment] = utils.find_optimal_segment_3D(this, data, mask, fitting, extraData);
            if strcmpi(fitting.solver,'mcmc') && strcmpi(fitting.mcmcClass,'mcmc_bayes') && NSegment > 1 && mcmc_bayes.needs_single_segment(fitting)
                error('gpuNODDI:singleSegment', ...
                    ['The mcmc_bayes prior couples voxels (free hierarchical or MRF) and needs the whole volume in one ' ...
                     'GPU call, but the data were divided into %d segments. Reduce the volume or use fixed hyperparameters.'], NSegment);
            end

            out = [];
            for kseg = 1:NSegment
                if NSegment > 1
                    fprintf('Running #Segment = %d/%d \n',kseg,NSegment);
                    disp   ('------------------------')
                end
                fitRange    = seg(kseg).fit;
                ownedRange  = seg(kseg).owned;
                [dataSeg, maskSeg, extraDataSeg, pars0Seg] = this.slice_segment(data, mask, fitRange, extraData, pars0);
                fitSeg      = mcmc_bayes.slice_voxel_maps(fitting, fitRange, size(mask,1:3));
                if isfield(fitting, 'rotinvSigma') && ~isscalar(fitting.rotinvSigma); fitSeg.rotinvSigma = fitting.rotinvSigma(:,:,fitRange); end
                outSeg      = this.fit(dataSeg, maskSeg, fitSeg, extraDataSeg, pars0Seg);
                outSeg      = utils.crop_segment_output(outSeg, seg(kseg));
                out         = utils.restore_segment_structure(out, outSeg, ownedRange, kseg);
            end
            out.mask        = mask;
            out.signalScale = signalScale;
            if strcmpi(fitting.signalType, 'rotinv'); out.invariants = data; out.shell = this.shell; end

            % S0 back in data units (the fit uses the data normalised by signalScale)
            out = utils.rescale_S0(out, signalScale, mask, fitting);

            % Watson concentration and fibre direction of each point estimate
            switch fitting.solver
                case 'askadam'; src = {'final', 'min'};
                case 'mcmc';    src = {'mean', 'median', 'mode'};
            end
            for ks = 1:numel(src)
                if isfield(out, src{ks}) && isstruct(out.(src{ks})) && isfield(out.(src{ks}), 'ODI')
                    e = out.(src{ks});
                    out.(src{ks}).kappa = gpuNODDI.odi2kappa(e.ODI) .* mask;
                    if isfield(e, 'theta')
                        out.(src{ks}).fibreDir = cat(4, sin(e.theta).*cos(e.phi), sin(e.theta).*sin(e.phi), cos(e.theta)) .* mask;
                    end
                end
            end

            switch fitting.solver
                case 'askadam'
                    askadam.save_askadam_output(fitting.outputFilename,out)
                case 'mcmc'
                    mcmc.save_mcmc_output(fitting.outputFilename,out)
            end
        end

        % Data fitting function (data: normalised signal, or the invariants for 'rotinv')
        function [out] = fit(this, data, mask, fitting, extraData, pars0)
            gpool = gpuDevice;
            dims  = size(data,1:3);
            if nargin < 3 || isempty(mask); mask = ones(dims,'logical'); end
            if nargin < 4; fitting = struct(); end
            if nargin < 5; extraData = []; end %#ok<NASGU>
            if nargin < 6; pars0 = []; end
            fitting                 = this.check_set_default(fitting);
            this                    = this.updateProperty(fitting);
            fitting.modelParams     = this.modelParams;
            if isempty( fitting.ub); fitting.ub = this.ub(1:numel(fitting.modelParams)); end
            if isempty( fitting.lb); fitting.lb = this.lb(1:numel(fitting.modelParams)); end
            if ~isempty(pars0); for km = 1:numel(this.modelParams); if isfield(pars0, this.modelParams{km}); pars0.(this.modelParams{km}) = single(pars0.(this.modelParams{km})); end; end; end

            w = ones(size(data),'single'); floor2 = [];
            if strcmpi(fitting.signalType, 'rotinv')
                w = this.rotinv_weights(fitting, data, mask);
                if isfield(fitting, 'rotinvSigma') && ~isempty(fitting.rotinvSigma)
                    s2 = double(fitting.rotinvSigma).^2;
                    if ~isscalar(s2)
                        if isequal(size(s2, 1:3), size(mask, 1:3)); s2 = reshape(s2(mask > 0), 1, []);
                        else; s2 = median(s2(s2 > 0));                                  % GPU memory probe (subset of voxels)
                        end
                    end
                    floor2 = single(double(this.riFloor) .* s2);                       % [K,Nv] (or [K,1])
                end
            end
            if isempty(pars0);  pars0 = this.determine_x0(data,mask,fitting); end

            switch fitting.solver
                case 'askadam'
                    out         = askadam().optimisation(data, mask, w, pars0, fitting, @this.FWD, fitting.solver, fitting, floor2);
                case 'mcmc'
                    fitting.xStepSize = this.step;
                    out         = feval(fitting.mcmcClass).optimisation(data, mask, w, pars0, fitting, @this.FWD, fitting.solver, fitting);
            end
            disp('The estimation is completed.');
            reset(gpool)
        end

        %% Data preparation

        % normalise by the mean b = 0 signal (lowest b if none); exclude NaN/Inf and background voxels
        function [data, mask, signalScale] = prepare_data(this, data, mask)
            [data, mask]    = utils.remove_img_naninf(data, mask);
            isLowest        = this.b == min(this.b);
            signalScale     = mean(data(:,:,:,isLowest), 4);
            v               = sort(signalScale(mask));
            if isempty(v); v = 0; end
            thres           = this.thres_bkg * v(max(1, ceil(0.99*numel(v))));
            mask_bkg        = signalScale <= max(thres, 0);
            if any(mask(:) & mask_bkg(:))
                fprintf('Signal mask updated: %d background voxels excluded (b = 0 signal <= %.3g).\n', nnz(mask & mask_bkg), thres);
                disp('Please use the updated mask (out.mask) in subsequent analysis.');
            end
            mask            = mask & ~mask_bkg;
            signalScale     = signalScale .* mask;
            data            = data ./ max(signalScale, eps('single'));
            data(~repmat(mask, [1 1 1 size(data,4)])) = 0;
        end

        % true if the design supports the rotational invariants (b = 0 volumes, at least 6 directions per shell)
        function ok = rotinv_design_ok(this)
            ok = any(this.shellIdx == 0) && ~isempty(this.shell) && all(arrayfun(@(k) nnz(this.shellIdx == k) >= 6, 1:numel(this.shell)));
        end

        % 'rotinv' requires b = 0 volumes and at least 6 directions per shell
        function check_rotinv_design(this)
            if ~any(this.shellIdx == 0)
                error('gpuNODDI:noB0', 'signalType ''rotinv'' needs b = 0 volumes (the invariants are normalised by the b = 0 signal).');
            end
            for k = 1:numel(this.shell)
                if nnz(this.shellIdx == k) < 6
                    error('gpuNODDI:design', 'Shell b = %.3g has %d directions; the order-2 invariant needs at least 6.', this.shell(k), nnz(this.shellIdx == k));
                end
            end
        end

        % rotational invariants of order 0 and 2 of each shell, normalised by the mean b = 0 signal:
        % F_l = |c_l| / sqrt(4 pi (2l+1)) with c_l the real SH coefficients of order l (normalisation of
        % DWIutility.Sl), fitted to an even order L <= 8 (at most Nk/2 coefficients, condition number <= 10) to
        % limit the leakage from l >= 4 without amplifying the noise.
        % For an axially symmetric signal F_l = (1/2) int_{-1}^{1} S(t) P_l(t) dt.
        function [Y, signalScale, mask] = invariants(this, data, mask)
        % Y [x,y,z,2K]: F0 of the K shells, then F2 of the K shells
            [data, mask] = utils.remove_img_naninf(single(data), mask > 0);
            signalScale  = mean(data(:,:,:,this.shellIdx == 0), 4);
            v            = sort(signalScale(mask)); if isempty(v); v = 0; end
            thres        = this.thres_bkg * v(max(1, ceil(0.99*numel(v))));
            mask_bkg     = signalScale <= max(thres, 0);
            if any(mask(:) & mask_bkg(:))
                fprintf('Signal mask updated: %d background voxels excluded (b = 0 signal <= %.3g).\n', nnz(mask & mask_bkg), thres);
            end
            mask         = mask & ~mask_bkg;
            signalScale  = signalScale .* mask;
            dims = size(mask, 1:3); K = numel(this.shell);
            S    = reshape(data, [], numel(this.b)) ./ max(signalScale(:), eps('single'));
            Y    = zeros(prod(dims), 2*K, 'single');
            for k = 1:K
                ii = this.shellIdx == k;
                [B, lidx] = this.shell_design(k);
                C  = (pinv(B) * double(S(:, ii)).').';
                Y(:, k)     = C(:, lidx == 0) / sqrt(4*pi);
                Y(:, K + k) = sqrt(sum(C(:, lidx == 2).^2, 2)) / sqrt(4*pi*5);
            end
            Y = reshape(Y, [dims 2*K]) .* mask;
        end

        % SH design of shell k for the invariants: order L <= 8 with at most Nk/2 coefficients and a condition number
        % <= 10 (a near-square fit amplifies the noise), at least 2
        function [B, lidx] = shell_design(this, k)
            ii = this.shellIdx == k; Nk = nnz(ii); gk = double(this.g(ii, :));
            L  = 2; while (L + 3) * (L + 4) / 2 <= Nk / 2 && L < 8; L = L + 2; end
            [B, lidx] = gpuNODDI.real_sh(gk, L);
            while L > 2 && cond(B) > 10; L = L - 2; [B, lidx] = gpuNODDI.real_sh(gk, L); end
        end

        % 'rotinv' weights: inverse noise variance of each invariant (L2, mcmc) or its inverse SD (L1, huber), normalised
        % to mean 1 over the mask; 'uniform': ones. Var(F_l) / sigma^2 = c_l + F_l^2 / Nb0: c_l from the directions of
        % the shell (riVar), F_l^2 / Nb0 from the normalisation by the mean of the Nb0 b = 0 volumes (relative noise
        % sigma^2/Nb0 on every invariant of the voxel), with F_l the measured invariant. Y [x,y,z,2K]; w same size.
        function w = rotinv_weights(this, fitting, Y, mask)
            if strcmpi(fitting.rotinvWeights, 'uniform'); w = ones(size(Y), 'single'); return; end
            Nb0 = nnz(this.shellIdx == 0);
            v   = reshape(double(this.riVar), 1, 1, 1, []) + double(Y).^2 / Nb0;
            if strcmpi(fitting.solver, 'askadam') && any(strcmpi(fitting.lossFunction, {'l1', 'huber'})); w = 1 ./ sqrt(v);
            else; w = 1 ./ v; end
            wm  = w(repmat(mask > 0, [1 1 1 size(w,4)])); if isempty(wm); wm = 1; end
            w   = single(w / mean(wm));
        end

        %%%%% Prior estimation related functions %%%%%

        function x0 = determine_x0(this, y, mask, fitting)
            disp('---------------');
            disp('Starting points');
            disp('---------------');
            dims = size(mask,1:3);
            if ischar(fitting.start)
                switch lower(fitting.start)
                    case 'prior'
                        x0 = this.estimate_prior(y, mask, fitting);
                    case 'default'
                        fprintf('Using default starting points for all voxels at [%s]: [%s]\n', cell2str(this.modelParams),replace(num2str(this.startPoint(:).',' %.2f'),' ',','));
                        x0 = utils.initialise_x0(dims,this.modelParams,this.startPoint);
                    otherwise
                        error('gpuNODDI:start', 'fitting.start must be ''prior'', ''default'' or a numeric array (got ''%s'').', fitting.start);
                end
            else
                x0 = fitting.start(:);
                fprintf('Using user-defined starting points for all voxels at [%s]: [%s]\n',cell2str(this.modelParams),replace(num2str(x0(:).',' %.2f'),' ',','));
                x0 = utils.initialise_x0(dims,this.modelParams,x0);
            end
            x0 = mcmc.set_boundary(x0,fitting.ub,fitting.lb);
            fprintf('Estimation lower bound [%s]: [%s]\n', cell2str(this.modelParams),replace(num2str(fitting.lb(:).',' %.2f'),' ',','));
            fprintf('Estimation upper bound [%s]: [%s]\n', cell2str(this.modelParams),replace(num2str(fitting.ub(:).',' %.2f'),'  ',','));
            disp('---------------');
        end

        % starting points: best point of a grid over (ficvf, ODI, fiso) by least squares; 'full': fibre direction =
        % principal eigenvector of a log-linear DTI fit (b <= 1.5 ms/um2 if available), S0 = 1 (normalised data)
        function pars0 = estimate_prior(this, y, mask, fitting)
            disp('Estimate starting points (grid search over ficvf, ODI, fiso) ...');
            t0   = tic;
            dims = size(mask,1:3); iv = find(mask);
            Y    = double(reshape(y, [], size(y,4)).'); Y = Y(:, iv);                  % [Nmeas, Nm]
            [gf, go, gi] = ndgrid(0.05:0.1:0.95, [0.03 0.06 0.1 0.15 0.2 0.3 0.4 0.55 0.7 0.85], 0:0.1:0.6);
            best = inf(1, numel(iv)); bi = ones(1, numel(iv)); Yg = gpuArray(single(Y));
            vals = struct();
            if strcmpi(fitting.signalType, 'rotinv')
                s = this.FWD(struct('ficvf', gf(:).', 'fiso', gi(:).', 'ODI', go(:).'));      % [2K, Ngrid]
                for k = 1:numel(gf)
                    r = gather(sum((s(:, k) - Yg).^2, 1)); upd = r < best; best(upd) = r(upd); bi(upd) = k;
                end
            else
                b = double(this.b); g = double(this.g);
                useB = b > 0 & b <= max(1.5, min(b(b > 0)));
                X    = [ -b(useB) .* [g(useB,1).^2, g(useB,2).^2, g(useB,3).^2, 2*g(useB,1).*g(useB,2), 2*g(useB,1).*g(useB,3), 2*g(useB,2).*g(useB,3)], ones(nnz(useB),1) ];
                Dt   = X \ log(max(Y(useB,:), 1e-3));
                [V, E] = pageeig(reshape(Dt([1 4 5; 4 2 6; 5 6 3], :), 3, 3, []));
                E9   = reshape(real(E), 9, []); [~, imax] = max(E9([1 5 9], :), [], 1);    % largest eigenvalue
                V    = real(V); mu = zeros(3, numel(iv));
                for k = 1:3; Vk = reshape(V(k,:,:), 3, []); mu(k,:) = Vk(sub2ind([3 numel(iv)], imax, 1:numel(iv))); end
                bad  = ~all(isfinite(mu), 1); mu(:, bad) = repmat([0;0;1], 1, nnz(bad));
                mu(:, mu(3,:) < 0) = -mu(:, mu(3,:) < 0);
                vals.theta = acos(min(max(mu(3,:), -1), 1)); vals.phi = atan2(mu(2,:), mu(1,:)); vals.S0 = ones(1, numel(iv));
                if strcmpi(fitting.priorGrid, 'rotinv') && this.rotinv_design_ok()
                    % grid on the rotational invariants of the data (fast: one forward call for the whole grid); the
                    % fibre direction comes from the DTI fit above
                    Yi = this.invariants(y, mask); Yi = reshape(Yi, [], size(Yi, 4)).';
                    Yi = gpuArray(single(Yi(:, iv)));                                     % [2K, Nm]
                    s  = this.FWD(struct('ficvf', gf(:).', 'fiso', gi(:).', 'ODI', go(:).'));    % [2K, Ngrid]
                    for k = 1:numel(gf)
                        r = gather(sum((s(:, k) - Yi).^2, 1)); upd = r < best; best(upd) = r(upd); bi(upd) = k;
                    end
                else
                    th = gpuArray(single(vals.theta)); ph = gpuArray(single(vals.phi));
                    for k = 1:numel(gf)
                        s = this.FWD(struct('S0', 1, 'ficvf', gf(k), 'fiso', gi(k), 'ODI', go(k), 'theta', th, 'phi', ph));
                        r = gather(sum((s - Yg).^2, 1)); upd = r < best; best(upd) = r(upd); bi(upd) = k;
                    end
                end
            end
            vals.ficvf = gf(bi); vals.fiso = gi(bi); vals.ODI = go(bi);
            for km = 1:numel(this.modelParams)
                x = zeros(dims, 'single');
                if strcmp(this.modelParams{km}, 'noise'); x(:) = this.startPoint(km);
                else
                    % keep starts >= 2% of the range inside the bounds: askadam's sigmoid transform is flat at a bound
                    % (a start at fiso = 0 sits at logit ~ -9 and needs thousands of Adam steps to move)
                    lo = fitting.lb(km); hi = fitting.ub(km); d = 0.02 * (hi - lo);
                    x(iv) = min(max(vals.(this.modelParams{km}), lo + d), hi - d);
                end
                pars0.(this.modelParams{km}) = x;
            end
            fprintf('Starting points estimated in %.1f s.\n', toc(t0));
        end

        % segment data based on slice
        function [dataSeg, maskSeg, extraDataSeg, pars0Seg] = slice_segment(this, data, mask, slice, extraData, pars0)
            dataSeg     = data(:,:,slice,:,:,:,:,:,:);
            maskSeg     = mask(:,:,slice);
            extraDataSeg= [];
            if ~isempty(pars0)
                for km = 1:numel(this.modelParams)
                    if isfield(pars0, this.modelParams{km})
                        pars0Seg.(this.modelParams{km}) = pars0.(this.modelParams{km})(:,:,slice);
                    end
                end
            else
                pars0Seg = [];
            end
            if ~isempty(extraData)
                fields = fieldnames(extraData);
                for kfield = 1:numel(fields)
                    if ~ismatrix(extraData.(fields{kfield}))
                        extraDataSeg.(fields{kfield}) = extraData.(fields{kfield})(:,:,slice,:,:,:,:,:,:,:,:);
                    end
                end
            end
        end

        %%  Signal related functions

        % Forward model: the signal ('full', pars with theta / phi) or the invariants ('rotinv', pars without them)
        function s = FWD(this, pars, solver, fitting, floor2) %#ok<INUSL>
        % pars fields are [1,Nv] (askadam, mcmc 'MH') or [1,Nv,Nwalker] (mcmc 'ensemble'); scalars are broadcast.
        % 'full': s [Nb,Nv(,Nwalker)], S0 = 1 if absent (mcmc_bayes with S0Param = 'S0').
        % 'rotinv': s = [F0(shells); F2(shells)], [2K,Nv(,Nwalker)]; floor2 ([K,Nv] or [K,1], optional): noise floor of
        % F2^2, the model is then sqrt(F2^2 + floor2) (the mean of the norm at high SNR).
            sz  = size(pars.ODI); if numel(sz) < 3; sz(3) = 1; end
            f   = @(x) reshape(x, 1, []);
            isFull = isfield(pars, 'theta');
            nn = [numel(pars.ODI), numel(pars.ficvf), numel(pars.fiso)];
            if isFull; nn(end+1) = numel(pars.theta); end
            Nf  = max(nn);
            ex  = @(x) f(x) .* ones(1, Nf, 'like', f(x));                          % broadcast scalars
            ODI = ex(pars.ODI); fic = ex(pars.ficvf); fis = ex(pars.fiso);
            % Watson moments p_l = <P_l(t)> by quadrature (density normalised on [0,1])
            kap = gpuNODDI.odi2kappa(ODI);
            Wq  = exp(kap .* (this.tq.^2 - 1));                                     % [Nq, Nf]
            pl  = (this.Pq * Wq) ./ (this.wq * Wq);                                 % [NL, Nf], pl(1) = 1
            t2  = (1 + 2 .* pl(2,:)) ./ 3;                                          % <t^2>
            % extra-neurite tensor averaged over the Watson distribution (tortuosity)
            dperp = this.dpar .* (1 - fic);
            dpw   = dperp + (this.dpar - dperp) .* t2;                              % along the mean direction
            dtw   = dperp + (this.dpar - dperp) .* (1 - t2) ./ 2;                   % perpendicular
            if isFull
                th  = ex(pars.theta); ph = ex(pars.phi);
                c   = this.g(:,1) .* (sin(th).*cos(ph)) + this.g(:,2) .* (sin(th).*sin(ph)) + this.g(:,3) .* cos(th);   % [Nb, Nf]
                % dispersed sticks: sum_l (2l+1)/2 k_l(b) p_l P_l(c)
                Eic = this.Cic(:,1) .* pl(1,:);
                Pm2 = ones(size(c), 'like', c); Pm1 = c;
                for n = 1:this.lmax - 1
                    Pn = ((2*n + 1) .* c .* Pm1 - n .* Pm2) ./ (n + 1);
                    Pm2 = Pm1; Pm1 = Pn;
                    if mod(n + 1, 2) == 0
                        l = (n + 1) / 2 + 1;
                        Eic = Eic + this.Cic(:, l) .* pl(l, :) .* Pn;
                    end
                end
                Eec   = exp(-this.b .* (dtw + (dpw - dtw) .* c.^2));
                s     = (1 - fis) .* (fic .* Eic + (1 - fic) .* Eec) + fis .* exp(-this.b .* this.diso);
                if isfield(pars,'S0'); S0 = pars.S0; if ~isscalar(S0); S0 = ex(S0); end; s = S0 .* s; end
            else
                bsh   = this.shell;                                                 % [K,1]
                F0ic  = this.Kri(:,1) .* ones(1, Nf, 'like', ODI);
                F2ic  = this.Kri(:,2) .* pl(2,:);
                dd    = reshape(dpw - dtw, 1, 1, []);
                E     = exp(-bsh.' .* this.te.^2 .* dd);                            % [Ne,K,Nf]
                att   = exp(-bsh .* dtw);
                F0ec  = att .* reshape(sum(this.Pe(1,:).' .* E, 1), numel(bsh), []);
                F2ec  = att .* reshape(sum(this.Pe(2,:).' .* E, 1), numel(bsh), []);
                F0    = (1 - fis) .* (fic .* F0ic + (1 - fic) .* F0ec) + fis .* exp(-bsh .* this.diso);
                F2    = (1 - fis) .* (fic .* F2ic + (1 - fic) .* F2ec);
                if nargin < 5 || isempty(floor2); floor2 = 1e-12; end
                s     = [F0; sqrt(F2.^2 + floor2)];                                 % |F2| (both terms share the sign) + floor
            end
            if sz(3) > 1; s = reshape(s, size(s,1), sz(2), sz(3)); end
        end

    end

    methods(Static)

        %% Utility

        function k = odi2kappa(ODI)
            k = 1 ./ tan(pi/2 .* min(max(ODI, 1e-4), 1 - 1e-6));
        end

        function ODI = kappa2odi(k)
            ODI = 2/pi .* atan(1 ./ k);
        end

        % Gauss-Legendre nodes and weights on [0,1] (Golub-Welsch)
        function [t, w] = gauss_legendre(n)
            k  = 1:n-1; be = k ./ sqrt(4*k.^2 - 1);
            [V, D] = eig(diag(be, 1) + diag(be, -1));
            [x, o] = sort(diag(D)); w = 2 * V(1, o).'.^2;
            t = (x + 1) / 2; w = w / 2;
        end

        % even Legendre polynomials P_0, P_2, ..., P_lmax at x (row), [lmax/2+1, numel(x)]
        function P = legendre_even(x, lmax)
            P = zeros(lmax/2 + 1, numel(x)); Pm2 = ones(size(x)); Pm1 = x; P(1,:) = Pm2;
            for n = 1:lmax - 1
                Pn = ((2*n + 1) .* x .* Pm1 - n .* Pm2) ./ (n + 1); Pm2 = Pm1; Pm1 = Pn;
                if mod(n + 1, 2) == 0; P((n + 1)/2 + 1, :) = Pn; end
            end
        end

        % real orthonormal spherical harmonics of even order 0..lmax at unit directions g [N,3]: B [N,Ncoef], lidx
        % the order of each column
        function [B, lidx] = real_sh(g, lmax)
            th = acos(min(max(g(:,3), -1), 1)); ph = atan2(g(:,2), g(:,1)); B = []; lidx = [];
            for l = 0:2:lmax
                P = legendre(l, cos(th).', 'norm');                                % [l+1, N], int_{-1}^{1} P^2 dx = 1
                B = [B, P(1,:).' / sqrt(2*pi)]; lidx = [lidx, l]; %#ok<AGROW>
                for m = 1:l
                    B = [B, P(m+1,:).' .* cos(m*ph) / sqrt(pi), P(m+1,:).' .* sin(m*ph) / sqrt(pi)]; lidx = [lidx, l, l]; %#ok<AGROW>
                end
            end
        end

        % check and set default fitting algorithm parameters
        function fitting2 = check_set_default(fitting)
            if ~isfield(fitting,'solver');      fitting.solver = 'askadam';        end
            if strcmpi(fitting.solver,'askadam')
                fitting2 = askadam.check_set_default_basic(fitting);
                if ~isfield(fitting,'regmap');      fitting2.regmap = {'ficvf'};       end
                if ~iscell(fitting2.regmap);        fitting2.regmap = cellstr(fitting2.regmap); end
                if ~isfield(fitting,'tol');         fitting2.tol    = 0;               end   % see estimate
                if ~isfield(fitting,'convergenceGradTol'); fitting2.convergenceGradTol = 0; end   % absolute; too large for the normalised L2 loss
                if ~isfield(fitting,'parameterTransform'); fitting2.parameterTransform = 'linear'; end   % see estimate
                rotinv = isfield(fitting,'signalType') && strcmpi(fitting.signalType,'rotinv');
                if ~isfield(fitting,'initialLearnRate'); fitting2.initialLearnRate = 0.03 - 0.02 * rotinv; end   % askadam: per-model learning-rate study (docs: askadam learning rate) ('full' 0.03, 'rotinv' 0.01)
                if ~isfield(fitting,'decayRate');        fitting2.decayRate        = 0; end
            else
                fitting2                = mcmc.check_set_default_basic(fitting);
                if ~isfield(fitting,'mcmcClass');   fitting2.mcmcClass = 'mcmc';    end
                fitting2.lossFunction   = [];
            end
            if ~isfield(fitting,'start');       fitting2.start      = 'prior';  end
            if ~isfield(fitting,'signalType');  fitting2.signalType = 'full';   end
            if ~isfield(fitting,'priorGrid');   fitting2.priorGrid  = 'rotinv'; end
            if ~any(strcmpi(fitting2.priorGrid, {'rotinv', 'full'}))
                error('gpuNODDI:priorGrid', 'fitting.priorGrid must be ''rotinv'' or ''full'' (got ''%s'').', fitting2.priorGrid);
            end
            if ~isfield(fitting,'rotinvWeights'); fitting2.rotinvWeights = 'inverseVariance'; end
            if ~any(strcmpi(fitting2.rotinvWeights, {'inverseVariance', 'uniform'}))
                error('gpuNODDI:rotinvWeights', 'fitting.rotinvWeights must be ''inverseVariance'' or ''uniform'' (got ''%s'').', fitting2.rotinvWeights);
            end
            if ~any(strcmpi(fitting2.signalType, {'full', 'rotinv'}))
                error('gpuNODDI:signalType', 'fitting.signalType must be ''full'' or ''rotinv'' (got ''%s'').', fitting2.signalType);
            end
        end

    end

end
