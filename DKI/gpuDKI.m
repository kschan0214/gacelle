classdef gpuDKI < handle
% Kwok-Shing Chan @ MGH
% kchan2@mgh.harvard.edu
% Date created: 24 November 2026
% Date modified: 25 November 2026 (opt-in joint TV of the kurtosis tensor, fitting.TVtype; normalised TV lambda,
%                fitting.TVnormalise; tol defaults)

    properties (GetAccess = public, SetAccess = protected)
    % ===== MODEL PARAMETER CONTRACT =====
    % Default parametrisation (fitting.tensorParam = 'elements'):
    % S0        : signal at b = 0; fitted relative to the mean b = 0 signal, returned in data units
    % Dxx..Dyz  : the 6 unique diffusion tensor elements [um2/ms], image (voxel-axis) frame of the b-vectors
    % W1111..   : the 15 unique kurtosis tensor elements [dimensionless] (W1111, W2222, W3333, W1112, W1113, W1222,
    %             W2223, W1333, W2333, W1122, W1133, W2233, W1123, W1223, W1233)
    % noise     : noise (mcmc only)
    % Option fitting.tensorParam = 'MDdeviatoric': the diffusion tensor as in gpuDTI (MD, dDxx, dDyy, Dxy, Dxz, Dyz).
    %
    % modelParams{k} <-> ub(k) <-> lb(k) <-> startPoint(k) <-> step(k)
    % These five arrays MUST stay the same length and index-aligned.
    % Mutate only as a set, via updateProperty() - never assign into a
    % single element from outside the class, or these will desync.
    %
    % 'noise' is solver-conditional (mcmc only) and is kept LAST so that
    % updateProperty() can strip it by name without hardcoding an index.
    % Neither positive definiteness of D nor non-negative apparent kurtosis is enforced (box bounds only).
        modelParams     = {'S0';'Dxx';'Dyy';'Dzz';'Dxy';'Dxz';'Dyz'; ...
                           'W1111';'W2222';'W3333';'W1112';'W1113';'W1222';'W2223';'W1333';'W2333';'W1122';'W1133';'W2233';'W1123';'W1223';'W1233'; ...
                           'noise'};
        ub              = [2;   4;   4;   4;   2;   2;   2;  10;10;10;  3;3;3;3;3;3;  5;5;5;  3;3;3;   1];
        lb              = [0;   0;   0;   0;  -2;  -2;  -2;  -1;-1;-1; -3;-3;-3;-3;-3;-3; -1;-1;-1; -3;-3;-3;  0.001];
        startPoint      = [1; 0.8; 0.8; 0.8;   0;   0;   0;   1;1;1;   0;0;0;0;0;0;  1/3;1/3;1/3;  0;0;0;  0.05];
        step            = [0.01; 0.02*ones(6,1); 0.02*ones(15,1); 0.005];

    end

    properties
    % ===== USER-TUNABLE OPTIONS =====
    % Freely settable by users before fitting; no coupling between these.
        thres_bkg   = 0.01;     % voxels whose mean b = 0 signal is below thres_bkg * (99th percentile) are excluded
        Ndir_metric = 256;      % directions for the numerical MK (and 20 for RK) in the derived metrics

        epsilon     = utils.epsilon;

    end

    properties (GetAccess = public, SetAccess = protected)
    % ===== ACQUISITION PARAMETERS =====
    % Set once in the constructor from user-provided acquisition info.
    % Read-only after construction.
        b;          % [Nb,1] b-values [ms/um2]
        g;          % [Nb,3] unit gradient directions (zeros where b = 0)
        G4;         % [Nb,15] multiplicity-weighted 4th-order products of g, order of the W parameters
    end

    properties (GetAccess = public, SetAccess = protected)
    % ===== RUN STATE =====
        TVscale = [];       % data-loss scale of the last normalised-TV fit (one value per segment), see fitting.TVnormalise
    end

    properties (Constant)
        Wnames  = {'W1111';'W2222';'W3333';'W1112';'W1113';'W1222';'W2223';'W1333';'W2333';'W1122';'W1133';'W2233';'W1123';'W1223';'W1233'};
        Windex  = [1 1 1 1; 2 2 2 2; 3 3 3 3; 1 1 1 2; 1 1 1 3; 1 2 2 2; 2 2 2 3; 1 3 3 3; 2 3 3 3; ...
                   1 1 2 2; 1 1 3 3; 2 2 3 3; 1 1 2 3; 1 2 2 3; 1 2 3 3];
        Wmult   = [1; 1; 1; 4; 4; 4; 4; 4; 4; 6; 6; 6; 12; 12; 12];
    end

    methods

        % constructuor
        function this = gpuDKI(b, bvec)
        % Diffusion kurtosis imaging (DKI) model, fitted to the signal (not its logarithm)
        %   S(b,g) = S0 * exp( -b*Dapp + b^2*Dapp^2*Kapp/6 ),  Dapp = g'Dg,  Dapp^2*Kapp = MD^2 * sum W_ijkl g_i g_j g_k g_l
        % Jensen JH, Helpern JA, Ramani A, Lu H, Kaczynski K. Diffusional kurtosis imaging: the quantification of
        % non-Gaussian water diffusion by means of magnetic resonance imaging. Magn Reson Med 2005;53:1432-1440.
        % DOI: 10.1002/mrm.20508
        %
        % obj = gpuDKI(b, bvec)
        %       input:
        %           - b   : b-value of each volume of the data, in the same order [ms/um2] (1000 s/mm2 = 1 ms/um2)
        %           - bvec: gradient directions, [3,Nb] (or [Nb,3]), in the image (voxel-axis) frame of the data,
        %                   e.g. FSL bvecs; directions of b = 0 volumes are ignored
        %
        %  Authors:
        %  Kwok-Shing Chan (kchan2@mgh.harvard.edu)
        %
            b = double(b(:));
            if any(b < 0) || ~all(isfinite(b))
                error('gpuDKI:bval', 'b-values must be finite and non-negative [ms/um2].');
            end
            if max(b) > 20
                error('gpuDKI:bval', ['The largest b-value is %g: b must be in ms/um2 (1000 s/mm2 = 1 ms/um2). ' ...
                                      'Divide b in s/mm2 by 1000.'], max(b));
            end
            bvec = double(bvec);
            if size(bvec,1) ~= 3 && size(bvec,2) == 3; bvec = bvec.'; end
            if size(bvec,1) ~= 3 || size(bvec,2) ~= numel(b)
                error('gpuDKI:bvec', 'bvec must be [3,Nb] (or [Nb,3]) with Nb = numel(b) = %d.', numel(b));
            end
            nrm         = sqrt(sum(bvec.^2, 1));
            isDW        = b(:).' > 0;
            if any(isDW & ~(nrm > 0)) || ~all(isfinite(bvec(:)))
                error('gpuDKI:bvec', 'Every volume with b > 0 needs a finite, non-zero gradient direction.');
            end
            g           = bvec ./ max(nrm, eps);
            g(:, ~isDW) = 0;
            G4          = gpuDKI.g4products(g.');
            % identifiability: b = 0, >= 2 non-zero shells, rank of the DKI design
            X = [ones(numel(b),1), gpuDTI.bmatrix(b, g.'), (b.^2 / 6) .* G4];
            if ~any(~isDW) || numel(unique(round(b(isDW), 3))) < 2 || rank(X) < 22
                error('gpuDKI:design', ['DKI needs b = 0 volume(s), at least 2 non-zero b-values and at least 15 ' ...
                                        'non-collinear directions (rank of the DKI design is %d, need 22).'], rank(X));
            end
            if max(b) > 3.5
                warning('gpuDKI:bmax', 'Largest b-value %.2f ms/um2: the kurtosis expansion is usually valid up to about 3 ms/um2.', max(b));
            end
            this.b  = single(b);
            this.g  = single(g.');
            this.G4 = single(G4);

        end

        % update properties according to the solver and the tensor parametrisation
        function this = updateProperty(this, fitting)
        % Sets the parameter contract from fitting.tensorParam, then drops 'noise' unless the solver is mcmc.
        % Idempotent: the contract is rebuilt each time.

            if ~isfield(fitting,'tensorParam'); fitting.tensorParam = 'elements'; end
            C = gpuDKI.contract(fitting.tensorParam);
            this.modelParams    = C.modelParams;
            this.ub             = C.ub;
            this.lb             = C.lb;
            this.startPoint     = C.startPoint;
            this.step           = C.step;

            if ~strcmpi(fitting.solver,'mcmc')
                idx = find(ismember(this.modelParams,'noise'));
                this.modelParams(idx)       = [];
                this.lb(idx)                = [];
                this.ub(idx)                = [];
                this.startPoint(idx)        = [];
                this.step(idx)              = [];
            end

        end

        % display some info about the input data and model parameters
        function display_data_model_info(this)

            disp('================================================');
            disp('Diffusion kurtosis imaging (DKI), signal-domain fit');
            disp('================================================');
            disp('----------------')
            disp('Data Information');
            disp('----------------')
            bu = unique(round(double(this.b), 4));
            fprintf('b-values (ms/um2)              : [%s] \n', num2str(bu.',' %.3f'));
            fprintf('Number of volumes              : %d (%d with b > 0)\n', numel(this.b), nnz(this.b > 0));

        end

        %% higher-level data fitting functions

        function  [out] = estimate(this, data, mask, extraData, fitting, pars0)
        % Input
        % -----------
        % data      : 4D DWI, [x,y,z,dwi], one volume per entry of b / bvec, same order; real-valued, may be negative
        % mask      : 3D signal mask, [x,y,z]
        % extradata : not used, kept for the common interface ([] is fine; extraData.noiseSigma / .priorLabels for
        %             mcmc_bayes)
        % fitting   : fitting algorithm parameters
        %   .solver         : 'askadam' (default) | 'mcmc'
        %   .tensorParam    : 'elements' (default) | 'MDdeviatoric' (diffusion tensor part, as gpuDTI)
        %   .start          : 'prior' (default, weighted log-linear DKI fit of the positive signal) | 'default' | 1xM
        %   .tol            : askadam stop when the loss is below tol; default 0 here (the normalised L2 loss is
        %                     below askadam's generic 1e-3 from the start at a b = 0 SNR above ~30)
        %   .lambda, .regmap, .TVmode : askadam spatial TV regularisation (see askadam); regmap = 'W' is short for the
        %                     15 kurtosis elements (a scalar lambda is then used for each)
        %   .constraint     : (askadam, opt-in) struct('lambda', 0, 'Ndir', 64, 'isKmax', true), see constraint_regulariser
        %   .TVnormalise    : (askadam, opt-in) false (default) | true: the TV lambda is multiplied by the median
        %                     per-voxel data loss of a voxel-wise pre-fit (same settings without TV, at most
        %                     TVprefitIteration iterations; also the starting point), so that lambda does not depend on
        %                     the noise level, the protocol or the loss function. out.TVscale reports the scale.
        %   .TVtype         : (askadam, regmap = 'W') 'element' (default: askadam TV, an L1 norm of each kurtosis
        %                     element separately) | 'joint': one smoothed norm of the spatial gradient of the whole
        %                     kurtosis tensor (elements weighted by their multiplicity, independent of the scanner frame),
        %                     see joint_tv_cost; lambda is then a scalar
        %   .TVepsilon      : ('joint') smoothing of the norm at zero gradient, default 1e-3
        %   .TVscale        : (with TVnormalise) data-loss scale to use instead of the pre-fit
        %   .TVprefitIteration : (with TVnormalise) maximum iterations of the pre-fit, default 500
        % pars0     : structure of starting points, one field per model parameter (optional)
        %
        % Output
        % -----------
        % out       : output structure contains all parameter estimation results
        %   .signalScale         : 3D map, mean b = 0 signal used to normalise the data for the fit; S0 is returned
        %                          in data units (out.S0Units = 'data')
        %   .mask                : final signal mask
        %   .<estimate>.derived  : tensor metrics of each point estimate (out.final/.min for askadam, out.mean/.median/
        %                          .mode for mcmc): DTI metrics (MD, AD, RD, FA, V1, L, nonPSD) and MK, AK, RK
        %                          (numerical, as MRtrix tensor2metric)
        %

            this.display_data_model_info;
            if nargin < 4; extraData    = []; end
            if nargin < 5; fitting      = struct(); end

            fitting = this.check_set_default(fitting);
            this    = this.updateProperty(fitting);
            [extraData, voxelMaps] = mcmc_bayes.take_voxel_maps(extraData);

            if nargin < 6; pars0        = []; end
            if size(data,4) ~= numel(this.b)
                error('gpuDKI:dataSize', 'The data have %d volumes but the object has %d b-values.', size(data,4), numel(this.b));
            end
            if ~isreal(data)
                error('gpuDKI:complexData', 'The data must be real-valued (magnitude, or phase-corrected real).');
            end

            data    = single(data);
            mask    = mask >0;
            [data, mask, signalScale] = this.prepare_data(data, mask);
            if ~isempty(pars0); for km = 1:numel(this.modelParams); pars0.(this.modelParams{km}) = single(pars0.(this.modelParams{km})); end; end
            if strcmpi(fitting.solver, 'askadam') && isfield(fitting, 'voxelSize') && isempty(fitting.voxelSize)
                fitting.voxelSize = [1 1 1];
            end

            fitting = mcmc_bayes.voxel_maps_to_fitting(fitting, voxelMaps, mask, signalScale);
            [seg,NSegment] = utils.find_optimal_segment_3D(this, data, mask, fitting, extraData);
            this.TVscale = [];                                          % drop the values of the memory probe
            if strcmpi(fitting.solver,'mcmc') && strcmpi(fitting.mcmcClass,'mcmc_bayes') && NSegment > 1 && mcmc_bayes.needs_single_segment(fitting)
                error('gpuDKI:singleSegment', ...
                    ['The mcmc_bayes prior couples voxels (free hierarchical or MRF) and needs the whole volume in one ' ...
                     'GPU call, but the data were divided into %d segments. Reduce the volume or use fixed hyperparameters.'], NSegment);
            end

            out = [];
            for kseg = 1:NSegment
                if NSegment > 1
                    fprintf('Running #Segment = %d/%d \n',kseg,NSegment);
                    disp   ('------------------------')
                end
                fitRange                        = seg(kseg).fit;
                ownedRange                      = seg(kseg).owned;
                [dataSeg, maskSeg,extraDataSeg,pars0Seg]    = this.slice_segment(data, mask, fitRange, extraData, pars0);
                [outSeg] = this.fit(dataSeg,maskSeg,mcmc_bayes.slice_voxel_maps(fitting, fitRange, size(mask,1:3)),extraDataSeg,pars0Seg);
                outSeg = utils.crop_segment_output(outSeg, seg(kseg));
                out = utils.restore_segment_structure(out,outSeg,ownedRange,kseg);
            end
            out.mask        = mask;
            out.signalScale = signalScale;
            out = utils.rescale_S0(out, signalScale, mask, fitting);     % S0 in data units
            if ~isempty(this.TVscale); out.TVscale = this.TVscale; end

            % tensor metrics of each point estimate
            switch fitting.solver
                case 'askadam'; src = {'final', 'min'};
                case 'mcmc';    src = {'mean', 'median', 'mode'};
            end
            for ks = 1:numel(src)
                if isfield(out, src{ks}) && isstruct(out.(src{ks}))
                    out.(src{ks}).derived = gpuDKI.kurtosis_metrics(out.(src{ks}), mask, this.Ndir_metric);
                    fprintf('Tensor metrics in out.%s.derived: median MK %.3f, %.2f%% nonPSD diffusion tensors (masked voxels).\n', ...
                        src{ks}, median(out.(src{ks}).derived.MK(mask), 'omitnan'), 100 * nnz(out.(src{ks}).derived.nonPSD & mask) / max(nnz(mask), 1));
                end
            end

            switch fitting.solver
                case 'askadam'
                    askadam.save_askadam_output(fitting.outputFilename,out)
                case 'mcmc'
                    mcmc.save_mcmc_output(fitting.outputFilename,out)
            end

        end

        % Data fitting function
        function [out] = fit(this,data,mask,fitting, extraData, pars0)

            gpool = gpuDevice;
            dims = size(data,1:3);

            if nargin < 3 || isempty(mask); mask = ones(dims,'logical'); end
            if nargin < 4; fitting = struct(); end
            if nargin < 5; extraData = []; end %#ok<NASGU>

            fitting                 = this.check_set_default(fitting);
            this                    = this.updateProperty(fitting);
            fitting.modelParams     = this.modelParams;
            if isempty( fitting.ub); fitting.ub = this.ub(1:numel(fitting.modelParams)); end
            if isempty( fitting.lb); fitting.lb = this.lb(1:numel(fitting.modelParams)); end

            if nargin < 6; pars0 = [];
            else
                if ~isempty(pars0); for km = 1:numel(this.modelParams); pars0.(this.modelParams{km}) = single(pars0.(this.modelParams{km})); end; end
            end

            w = ones(size(data),'single');
            if isempty(pars0);  pars0 = this.determine_x0(data,mask,fitting); end

            switch fitting.solver
                case 'askadam'
                    if fitting.TVnormalise && any(cellfun(@(l) any(l(:) > 0), fitting.lambda))
                        % opt-in normalised TV lambda: lambda x data-loss scale of a voxel-wise pre-fit (also the start)
                        scale = fitting.TVscale;
                        if isempty(scale)
                            fit0 = fitting; fit0.lambda = num2cell(zeros(1, numel(fitting.lambda))); fit0.TVnormalise = false;
                            fit0.iteration = min(fitting.iteration, fitting.TVprefitIteration); fit0.outputFilename = [];
                            disp('Normalised TV: voxel-wise pre-fit for the data-loss scale and the starting point');
                            out0  = this.fit(data, mask, fit0, extraData, pars0);
                            scale = this.residual_scale(data, mask, out0.final, fitting.lossFunction);
                            for km = 1:numel(this.modelParams)
                                if isfield(out0.final, this.modelParams{km}); pars0.(this.modelParams{km}) = single(gather(out0.final.(this.modelParams{km}))); end
                            end
                            pars0 = mcmc.set_boundary(pars0, fitting.ub, fitting.lb);
                        end
                        this.TVscale(end+1) = scale;
                        fprintf('Normalised TV: data-loss scale %.4g, lambda %s -> %s\n', scale, mat2str(cell2mat(fitting.lambda(1)), 3), mat2str(cell2mat(fitting.lambda(1)) * scale, 3));
                        fitting.lambda = cellfun(@(l) l * scale, fitting.lambda, 'UniformOutput', false);
                    end
                    if strcmpi(fitting.TVtype, 'joint') && any(cellfun(@(l) any(l(:) > 0), fitting.lambda))
                        % opt-in joint TV of the kurtosis tensor (+ constraint), see dki_regulariser; askadam's
                        % element-wise TV is switched off (its lambda moves to the joint term)
                        wJ      = fitting.lambda{1};
                        fitting.lambda = num2cell(zeros(1, numel(fitting.lambda)));
                        tvInput = {mask, fitting.lambda, fitting.regmap, fitting.TVmode, fitting.voxelSize};
                        kc      = this.setup_constraint(fitting);
                        kc.jtv  = struct('weight', wJ, 'epsilon', fitting.TVepsilon, 'TVmode', fitting.TVmode, ...
                                         'voxelSize', fitting.voxelSize, 'mask', mask);
                        out     = askadam().optimisation(data, mask, w, pars0, fitting, {@this.FWD, @gpuDKI.dki_regulariser}, ...
                                                         {{fitting.solver, fitting}, {tvInput, kc}});
                    elseif fitting.constraint.lambda > 0
                        % opt-in constraint penalty (+ TV if fitting.lambda > 0), see constraint_regulariser
                        tvInput = {mask, fitting.lambda, fitting.regmap, fitting.TVmode, fitting.voxelSize};
                        out     = askadam().optimisation(data, mask, w, pars0, fitting, {@this.FWD, @gpuDKI.constraint_regulariser}, ...
                                                         {{fitting.solver, fitting}, {tvInput, this.setup_constraint(fitting)}});
                    else
                        out     = askadam().optimisation(data, mask, w, pars0, fitting, @this.FWD, fitting.solver, fitting);
                    end
                case 'mcmc'
                    fitting.xStepSize = this.step;
                    out         = feval(fitting.mcmcClass).optimisation(data, mask, w, pars0, fitting, @this.FWD, fitting.solver, fitting);
            end

            disp('The estimation is completed.');
            reset(gpool)

        end

        %% Data preparation

        % normalise by the mean b = 0 signal; exclude NaN/Inf and background voxels
        function [data, mask, signalScale] = prepare_data(this, data, mask)

            [data, mask]    = utils.remove_img_naninf(data, mask);
            isB0            = this.b == min(this.b);
            signalScale     = mean(data(:,:,:,isB0), 4);
            v               = sort(signalScale(mask));
            if isempty(v); v = 0; end
            thres           = this.thres_bkg * v(max(1, ceil(0.99*numel(v))));
            mask_bkg        = signalScale <= max(thres, 0);
            if any(mask(:) & mask_bkg(:))
                fprintf('Signal mask updated: %d background voxels excluded (mean b = 0 signal <= %.3g).\n', nnz(mask & mask_bkg), thres);
                disp('Please use the updated mask (out.mask) in subsequent analysis.');
            end
            mask            = mask & ~mask_bkg;
            signalScale     = signalScale .* mask;
            data            = data ./ max(signalScale, eps('single'));
            data(~repmat(mask, [1 1 1 size(data,4)])) = 0;

        end

        %%%%% Prior estimation related functions %%%%%

        function x0 = determine_x0(this,y,mask,fitting)

            disp('---------------');
            disp('Starting points');
            disp('---------------');
            dims = size(mask,1:3);
            if ischar(fitting.start)
                switch lower(fitting.start)
                    case 'prior'
                        x0 = this.estimate_prior(y,mask,fitting);
                    case 'default'
                        fprintf('Using default starting points for all voxels at [%s]: [%s]\n', cell2str(this.modelParams),replace(num2str(this.startPoint(:).',' %.2f'),' ',','));
                        x0 = utils.initialise_x0(dims,this.modelParams,this.startPoint);
                    otherwise
                        error('gpuDKI:start', 'fitting.start must be ''prior'', ''default'' or a numeric array (got ''%s'').', fitting.start);
                end
            else
                x0 = fitting.start(:);
                fprintf('Using user-defined starting points for all voxels at [%s]: [%s]\n',cell2str(this.modelParams),replace(num2str(x0(:).',' %.2f'),' ',','));
                x0 = utils.initialise_x0(dims,this.modelParams,x0);
            end
            x0 = mcmc.set_boundary(x0,fitting.ub,fitting.lb);
            fprintf('Estimation lower bound [%s]: [%s]\n',      cell2str(this.modelParams),replace(num2str(fitting.lb(:).',' %.2f'),' ',','));
            fprintf('Estimation upper bound [%s]: [%s]\n',      cell2str(this.modelParams),replace(num2str(fitting.ub(:).',' %.2f'),'  ',','));
            disp('---------------');
        end

        % weighted log-linear DKI fit of the positive signal for starting points
        function pars0 = estimate_prior(this, y, mask, fitting)
        % log S = log S0 - b g'Dg + b^2/6 * sum_k G4_k C_k, C = MD^2 W; weighted least squares with weights S^2,
        % non-positive measurements get weight 0; W = C / MD^2. Voxels where the fit fails keep the default start.

            disp('Estimate starting points using a weighted log-linear DKI fit of the positive signal ...')
            dims    = size(mask,1:3);
            Nv      = prod(dims);
            Nb      = numel(this.b);
            S       = double(reshape(y, Nv, Nb).');
            bd      = double(this.b);
            X       = [ones(Nb,1), gpuDTI.bmatrix(bd, double(this.g)), (bd.^2 / 6) .* double(this.G4)];   % [Nb, 22]
            P       = size(X, 2);
            W       = max(S, 0).^2;
            L       = log(max(S, realmin));  L(S <= 0) = 0;
            Xo      = zeros(Nb, P*P);
            for i = 1:P; for j = 1:P; Xo(:, (j-1)*P + i) = X(:,i) .* X(:,j); end; end
            M       = reshape(Xo.' * W, P, P, Nv);
            r       = reshape(X.' * (W .* L), P, 1, Nv);
            ridge   = 1e-8 * max(reshape(M(1,1,:), 1, []), eps);
            M       = M + reshape(ridge, 1, 1, Nv) .* eye(P);
            beta    = reshape(pagemldivide(M, r), P, Nv);
            el      = beta(2:7, :);
            MD      = mean(el(1:3, :), 1);
            Wel     = beta(8:22, :) ./ max(MD, 1e-3).^2;
            S0      = exp(beta(1, :));
            ok      = all(isfinite([S0; el; Wel]), 1) & mask(:).' & sum(W > 0, 1) >= P & MD > 0;

            if ~isfield(fitting,'tensorParam'); fitting.tensorParam = 'elements'; end
            switch lower(fitting.tensorParam)
                case 'elements'
                    Pm = [S0; el; Wel];
                case 'mddeviatoric'
                    Pm = [S0; MD; el(1,:) - MD; el(2,:) - MD; el(4:6, :); Wel];
            end
            np      = numel(this.modelParams) - any(strcmp(this.modelParams, 'noise'));
            pars    = repmat(this.startPoint(1:np), 1, Nv);
            pars(:, ok) = Pm(:, ok);
            fprintf('Log-linear start: %d of %d masked voxels fitted, the rest at the default start.\n', nnz(ok), nnz(mask));

            lbP = fitting.lb(1:np); ubP = fitting.ub(1:np);
            pars = min(max(pars, lbP(:)), ubP(:));
            for km = 1:numel(this.modelParams)
                if strcmp(this.modelParams{km}, 'noise')
                    pars0.noise = single(ones(dims) * this.startPoint(km));
                else
                    pars0.(this.modelParams{km}) = single(reshape(pars(km,:), dims) .* mask);
                end
            end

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
                fields      = fieldnames(extraData);
                for kfield = 1:numel(fields)
                    if ~ismatrix(extraData.(fields{kfield}))
                        extraDataSeg.(fields{kfield}) = extraData.(fields{kfield})(:,:,slice,:,:,:,:,:,:,:,:);
                    end
                end
            end

        end

        %%  Signal related functions

        % Forward model
        function s = FWD(this, pars, solver, fitting) %#ok<INUSD>
        % pars fields are [1,Nv] (askadam, mcmc 'MH') or [1,Nv,Nwalker] (mcmc 'ensemble'); s is [Nb,Nv(,Nwalker)].
        % The diffusion-tensor parametrisation is read from the field names (MD present: 'MDdeviatoric'). Without S0
        % (e.g. mcmc_bayes with S0Param = 'S0') the amplitude is 1.

            if isfield(pars,'S0'); S0 = pars.S0; else; S0 = 1; end
            if isfield(pars,'MD')
                MD  = pars.MD;
                Dxx = MD + pars.dDxx;
                Dyy = MD + pars.dDyy;
                Dzz = MD - pars.dDxx - pars.dDyy;
            else
                Dxx = pars.Dxx; Dyy = pars.Dyy; Dzz = pars.Dzz;
                MD  = (Dxx + Dyy + Dzz) ./ 3;
            end
            gx = this.g(:,1); gy = this.g(:,2); gz = this.g(:,3); G = this.G4;
            Dapp = gx.^2 .* Dxx + gy.^2 .* Dyy + gz.^2 .* Dzz + ...
                   2 .* gx .* gy .* pars.Dxy + 2 .* gx .* gz .* pars.Dxz + 2 .* gy .* gz .* pars.Dyz;
            Wapp = G(:,1)  .* pars.W1111 + G(:,2)  .* pars.W2222 + G(:,3)  .* pars.W3333 + ...
                   G(:,4)  .* pars.W1112 + G(:,5)  .* pars.W1113 + G(:,6)  .* pars.W1222 + ...
                   G(:,7)  .* pars.W2223 + G(:,8)  .* pars.W1333 + G(:,9)  .* pars.W2333 + ...
                   G(:,10) .* pars.W1122 + G(:,11) .* pars.W1133 + G(:,12) .* pars.W2233 + ...
                   G(:,13) .* pars.W1123 + G(:,14) .* pars.W1223 + G(:,15) .* pars.W1233;
            s  = S0 .* exp(-this.b .* Dapp + (this.b.^2 ./ 6) .* MD.^2 .* Wapp);

        end

        % directions and b_max of the opt-in constraint penalty (fitting.constraint)
        function kc = setup_constraint(this, fitting)
            c   = fitting.constraint;
            Nd  = c.Ndir;                                           % half sphere (Kapp and Dapp are antipodally symmetric)
            k   = (0:Nd-1).' + 0.5; th = acos(1 - k/Nd); ph = pi * (1 + sqrt(5)) * k;
            n   = [sin(th).*cos(ph), sin(th).*sin(ph), cos(th)];
            kc  = struct('lambda', c.lambda, 'isKmax', c.isKmax, 'bmax', max(this.b), 'loss', lower(fitting.lossFunction), ...
                         'n', gpuArray(single(n)), 'G4', gpuArray(single(gpuDKI.g4products(n))));
        end

        % median over voxels of the per-voxel data loss of a point estimate (same norm as fitting.lossFunction), for the
        % normalised joint-TV lambda. data: normalised data [x,y,z,Nb] (as passed to fit); est: maps [x,y,z].
        function s = residual_scale(this, data, mask, est, lossFunction)
            mask = mask > 0; Nb = size(data, 4);
            p = struct();
            for km = 1:numel(this.modelParams)
                f = this.modelParams{km};
                if isfield(est, f); v = gather(est.(f)); p.(f) = reshape(single(v(mask)), 1, []); end
            end
            Y = reshape(gather(single(data)), [], Nb); Y = Y(mask(:), :).';        % [Nb,Nv]
            r = double(gather(this.FWD(p))) - double(Y);
            switch lower(lossFunction)
                case {'l1', 'huber'};   v = mean(abs(r), 1);
                case 'mse';             v = 0.5 * mean(r.^2, 1);
                otherwise;              v = mean(r.^2, 1);                         % 'l2'
            end
            s = median(v, 'omitnan');
        end

    end

    methods(Static)

        %% Utility

        % parameter contract of each parametrisation (noise last)
        function C = contract(tensorParam)
            switch lower(tensorParam)
                case 'elements'
                    D = struct('n', {{'S0';'Dxx';'Dyy';'Dzz';'Dxy';'Dxz';'Dyz'}}, ...
                               'ub', [2;4;4;4;2;2;2], 'lb', [0;0;0;0;-2;-2;-2], 'x0', [1;0.8;0.8;0.8;0;0;0], 'st', [0.01;0.02;0.02;0.02;0.02;0.02;0.02]);
                case 'mddeviatoric'
                    D = struct('n', {{'S0';'MD';'dDxx';'dDyy';'Dxy';'Dxz';'Dyz'}}, ...
                               'ub', [2;4;2;2;2;2;2], 'lb', [0;0;-2;-2;-2;-2;-2], 'x0', [1;0.8;0;0;0;0;0], 'st', [0.01;0.02;0.02;0.02;0.02;0.02;0.02]);
                otherwise
                    error('gpuDKI:tensorParam', 'fitting.tensorParam must be ''elements'' or ''MDdeviatoric'' (got ''%s'').', tensorParam);
            end
            % kurtosis elements: 4 identical indices (W1111..), 3+1 (W1112..), 2+2 (W1122..), 2+1+1 (W1123..)
            Wub = [10;10;10; 3;3;3;3;3;3; 5;5;5; 3;3;3];
            Wlb = [-1;-1;-1; -3;-3;-3;-3;-3;-3; -1;-1;-1; -3;-3;-3];
            Wx0 = [1;1;1; 0;0;0;0;0;0; 1/3;1/3;1/3; 0;0;0];
            C.modelParams   = [D.n; gpuDKI.Wnames; {'noise'}];
            C.ub            = [D.ub; Wub; 1];
            C.lb            = [D.lb; Wlb; 0.001];
            C.startPoint    = [D.x0; Wx0; 0.05];
            C.step          = [D.st; 0.02*ones(15,1); 0.005];
        end

        % multiplicity-weighted 4th-order products of the gradient directions, [Nb,15], order of gpuDKI.Wnames
        function G4 = g4products(g)
        % g [Nb,3]
            I  = gpuDKI.Windex; m = gpuDKI.Wmult;
            G4 = zeros(size(g,1), 15);
            for k = 1:15
                G4(:,k) = m(k) .* g(:,I(k,1)) .* g(:,I(k,2)) .* g(:,I(k,3)) .* g(:,I(k,4));
            end
        end

        % DTI and kurtosis metrics from a structure of parameter maps (either parametrisation)
        function T = kurtosis_metrics(est, mask, Ndir)
        % est  : structure with the diffusion tensor (as gpuDTI) and W1111..W1233 maps [x,y,z]
        % mask : (optional) 3D mask
        % Ndir : (optional) number of directions for MK, default 256
        % T    : gpuDTI.tensor_metrics output plus MK (mean of Kapp over Ndir directions), AK (Kapp along V1), RK (mean
        %        of Kapp over 20 directions perpendicular to V1); Kapp(n) = MD^2 W(n) / Dapp(n)^2 (MRtrix tensor2metric)
            if nargin < 3 || isempty(Ndir); Ndir = 256; end
            if nargin < 2; mask = []; end
            T    = gpuDTI.tensor_metrics(est, mask);
            dims = size(T.MD, 1:3); Nv = prod(dims);
            if isempty(mask); mask = true(dims); end
            v    = @(a) reshape(double(gather(a)), Nv, 1);
            Dv   = [v(T.Dxx) v(T.Dyy) v(T.Dzz) v(T.Dxy) v(T.Dxz) v(T.Dyz)];                     % [Nv,6]
            Wv   = zeros(Nv, 15);
            for k = 1:15; Wv(:,k) = v(est.(gpuDKI.Wnames{k})); end
            md   = mean(Dv(:,1:3), 2);
            % MK: Fibonacci sphere
            k    = (0:Ndir-1).' + 0.5; th = acos(1 - 2*k/Ndir); ph = pi * (1 + sqrt(5)) * k;
            nS   = [sin(th).*cos(ph), sin(th).*sin(ph), cos(th)];
            mk   = zeros(Nv, 1); ak = mk; rk = mk;
            V1   = reshape(double(T.V1), Nv, 3);
            chunk = 20000;
            for i0 = 1:chunk:Nv
                ii = i0:min(i0+chunk-1, Nv);
                mk(ii) = mean(gpuDKI.kapp_dirs(Dv(ii,:), Wv(ii,:), md(ii), nS), 2);
                % AK along V1, RK on the circle perpendicular to V1
                u  = V1(ii,:); u(~any(u,2),1) = 1;
                a  = repmat([1 0 0], numel(ii), 1); flip = abs(u(:,1)) > 0.9; a(flip,:) = repmat([0 1 0], nnz(flip), 1);
                e1 = cross(u, a, 2); e1 = e1 ./ max(vecnorm(e1, 2, 2), eps); e2 = cross(u, e1, 2);
                ak(ii) = gpuDKI.kapp_pervoxel(Dv(ii,:), Wv(ii,:), md(ii), u);
                acc = zeros(numel(ii), 1); tt = (0:19) * pi / 20;
                for t = tt
                    acc = acc + gpuDKI.kapp_pervoxel(Dv(ii,:), Wv(ii,:), md(ii), cos(t) .* e1 + sin(t) .* e2);
                end
                rk(ii) = acc / numel(tt);
            end
            r   = @(a) reshape(single(a), dims) .* mask;
            T.MK = r(mk); T.AK = r(ak); T.RK = r(rk);
        end

        % apparent kurtosis of each voxel along common directions n [Nd,3] -> [Nv,Nd]
        function K = kapp_dirs(Dv, Wv, md, n)
            B    = -gpuDTI.bmatrix(ones(size(n,1),1), n);         % [Nd,6] with the factor 2 on the off-diagonals
            Dapp = Dv * B.';                                      % [Nv,Nd]
            Wapp = Wv * gpuDKI.g4products(n).';                   % [Nv,Nd]
            K    = md.^2 .* Wapp ./ max(Dapp, 1e-6).^2;
        end

        % apparent kurtosis of each voxel along its own direction n [Nv,3] -> [Nv,1]
        function K = kapp_pervoxel(Dv, Wv, md, n)
            B    = [n(:,1).^2, n(:,2).^2, n(:,3).^2, 2*n(:,1).*n(:,2), 2*n(:,1).*n(:,3), 2*n(:,2).*n(:,3)];
            Dapp = sum(Dv .* B, 2);
            Wapp = sum(Wv .* gpuDKI.g4products(n), 2);
            K    = md.^2 .* Wapp ./ max(Dapp, 1e-6).^2;
        end

        % opt-in constraint penalty (askadam): Dapp >= 0, Kapp >= 0 and (isKmax) Kapp <= 3 / (bmax Dapp), the constraints
        % of MRtrix dwi2tensor -constrain, over kc.n directions (W(n) = sum W_ijkl n_i n_j n_k n_l, Kapp = MD^2 W(n) / Dapp^2).
        % Each violation is converted to the (normalised) signal error it causes at bmax, to first order:
        %   Dapp < 0          : bmax * max(-Dapp, 0)
        %   Kapp < 0          : (bmax^2 / 6) * MD^2 * max(-W(n), 0)
        %   Kapp > 3/(bmax D) : (bmax^2 / 6) * max(MD^2 W(n) - 3 Dapp / bmax, 0)
        % and penalised with the norm of the data-fidelity loss (kc.loss: |.| for 'L1' / 'huber', (.)^2 for 'L2', (.)^2/2
        % for 'mse'), so that lambda = 1 weighs a violation like a residual of the same size, for any loss and noise level.
        % loss = TV term + lambda * mean over voxels and directions of the sum of the three terms.
        function loss = constraint_regulariser(parameters, tvInput, kc)
            loss = spatial_total_variation(parameters, tvInput{:});
            p    = @(f) reshape(parameters.(f), 1, []);
            if isfield(parameters, 'MD')
                MD = p('MD'); Dxx = MD + p('dDxx'); Dyy = MD + p('dDyy'); Dzz = MD - p('dDxx') - p('dDyy');
            else
                Dxx = p('Dxx'); Dyy = p('Dyy'); Dzz = p('Dzz'); MD = (Dxx + Dyy + Dzz) ./ 3;
            end
            nx = kc.n(:,1); ny = kc.n(:,2); nz = kc.n(:,3);
            Dapp = nx.^2 .* Dxx + ny.^2 .* Dyy + nz.^2 .* Dzz + 2 .* nx .* ny .* p('Dxy') + 2 .* nx .* nz .* p('Dxz') + 2 .* ny .* nz .* p('Dyz');
            Wn   = 0;
            for k = 1:15; Wn = Wn + kc.G4(:,k) .* p(gpuDKI.Wnames{k}); end           % [Nd, Nv]
            c2   = kc.bmax.^2 ./ 6;
            e    = {kc.bmax .* max(-Dapp, 0), c2 .* MD.^2 .* max(-Wn, 0)};              % signal-equivalent violations
            if kc.isKmax
                e{end+1} = c2 .* max(MD.^2 .* Wn - 3 .* Dapp ./ kc.bmax, 0);
            end
            v = 0;
            for k = 1:numel(e)
                switch kc.loss
                    case {'l1', 'huber'}; v = v + e{k};
                    case 'mse';           v = v + 0.5 .* e{k}.^2;
                    otherwise;            v = v + e{k}.^2;                               % 'l2'
                end
            end
            loss = loss + kc.lambda .* mean(v, 'all');
        end

        % askadam regulariser with the opt-in joint TV: constraint (if kc.lambda > 0; askadam's TV term is zero here) +
        % kc.jtv.weight * joint_tv_cost of the 15 kurtosis elements
        function loss = dki_regulariser(parameters, tvInput, kc)
            if kc.lambda > 0
                loss = gpuDKI.constraint_regulariser(parameters, tvInput, kc);
            else
                loss = spatial_total_variation(parameters, tvInput{:});
            end
            loss = loss + kc.jtv.weight .* gpuDKI.joint_tv_cost(parameters, kc.jtv.mask, kc.jtv.voxelSize, kc.jtv.TVmode, kc.jtv.epsilon);
        end

        % joint (vectorial) TV of the kurtosis tensor: mean over the mask of
        %   sqrt( sum_e m_e sum_d |D_d W_e / h_d|^2 + epsilon^2 ) - epsilon
        % D_d: forward differences masked as askadam.gradient_operator / reg_TV; m_e: multiplicity of element e
        % (1/4/6/12), so that sum_e m_e W_e^2 is the squared Frobenius norm of the full tensor and the cost does not
        % depend on the orientation of the scanner frame; one norm over all elements and directions (the elements share
        % their edges); epsilon smooths the norm at zero gradient (differentiable for Adam).
        function cost = joint_tv_cost(parameters, mask, voxelSize, TVmode, epsilon)
            mask = mask > 0;
            S    = 0;
            for k = 1:15
                f = gpuDKI.Wnames{k}; img = parameters.(f);
                if ~isequal(size(img, 1:3), size(mask, 1:3)); img = utils.reshape_GD2ND(img, mask); end
                G = mask .* askadam.gradient_operator(img, voxelSize, TVmode);
                S = S + gpuDKI.Wmult(k) .* sum(G.^2, 4);
            end
            v    = sqrt(S + epsilon.^2) - epsilon;
            cost = sum(v .* mask, 'all') ./ max(nnz(mask), 1);
        end

        % check and set default fitting algorithm parameters
        function fitting2 = check_set_default(fitting)
            if ~isfield(fitting,'solver');      fitting.solver = 'askadam';        end
            % regmap = 'W' (or 'kurtosis'): TV on the 15 kurtosis elements, scalar lambda repeated
            if isfield(fitting,'regmap') && (ischar(fitting.regmap) || isstring(fitting.regmap)) && any(strcmpi(fitting.regmap, {'W','kurtosis'}))
                fitting.regmap = gpuDKI.Wnames.';
                if isfield(fitting,'lambda')
                    lam = fitting.lambda; if iscell(lam); lam = lam{1}; end
                    fitting.lambda = repmat({lam}, 1, 15);
                end
            end
            if strcmpi(fitting.solver,'askadam')
                fitting2 = askadam.check_set_default_basic(fitting);
                if ~isfield(fitting,'initialLearnRate'); fitting2.initialLearnRate = 0.01; end   % askadam: per-model learning-rate study (docs: askadam learning rate)
                if ~isfield(fitting,'decayRate');        fitting2.decayRate        = 2e-3; end
                if ~isfield(fitting,'parameterTransform'); fitting2.parameterTransform = 'linear'; end   % askadam: same accuracy as 'sigmoid' at convergence, faster (docs: askadam parameter transform)
                if ~isfield(fitting,'tol');                fitting2.tol = 0;                end   % askadam's 1e-3 is an absolute loss: the normalised L2 loss is below it at SNR > ~30
                if ~isfield(fitting,'convergenceGradTol'); fitting2.convergenceGradTol = 0; end   % absolute; too large for the normalised L2 loss
                if ~isfield(fitting,'regmap');      fitting2.regmap = {'S0'};           end
                if ~iscell(fitting2.regmap);        fitting2.regmap = cellstr(fitting2.regmap); end
                if ~iscell(fitting2.lambda);        fitting2.lambda = num2cell(fitting2.lambda); end
                if numel(fitting2.lambda) == 1 && numel(fitting2.regmap) > 1
                    fitting2.lambda = repmat(fitting2.lambda, 1, numel(fitting2.regmap));
                end
            else
                fitting2                = mcmc.check_set_default_basic(fitting);
                if ~isfield(fitting,'mcmcClass');   fitting2.mcmcClass = 'mcmc';    end
                fitting2.lossFunction   = [];
            end
            if ~isfield(fitting,'start');       fitting2.start       = 'prior';     end
            if ~isfield(fitting,'tensorParam'); fitting2.tensorParam = 'elements';  end
            gpuDKI.contract(fitting2.tensorParam);
            % opt-in constraint penalty (askadam only): Dapp >= 0, 0 <= Kapp [<= 3 / (bmax Dapp)] over Ndir directions
            cDef = struct('lambda', 0, 'Ndir', 64, 'isKmax', true);
            if ~isfield(fitting,'constraint') || ~isstruct(fitting.constraint); fitting2.constraint = struct(); end
            for f = fieldnames(cDef).'
                if ~isfield(fitting2.constraint, f{1}); fitting2.constraint.(f{1}) = cDef.(f{1}); end
            end
            if fitting2.constraint.lambda < 0
                error('gpuDKI:constraintLambda', 'fitting.constraint.lambda must be >= 0.');
            end
            if fitting2.constraint.lambda > 0 && ~strcmpi(fitting2.solver, 'askadam')
                warning('gpuDKI:constraintSolver', 'fitting.constraint is used by askadam only; ignored for mcmc.');
            end
            % opt-in normalised TV lambda (askadam only), see fit
            if ~isfield(fitting2, 'TVnormalise'); fitting2.TVnormalise = false; end
            if ~isfield(fitting2, 'TVscale');     fitting2.TVscale     = [];    end
            if ~isfield(fitting2, 'TVprefitIteration'); fitting2.TVprefitIteration = 500; end    % s within 1 %, maps within 1/15 of the TV effect (development/dki_jtv/prefit_test)
            if ~isfield(fitting2, 'TVtype');      fitting2.TVtype      = 'element'; end
            if ~isfield(fitting2, 'TVepsilon');   fitting2.TVepsilon   = 1e-3;  end
            if ~any(strcmpi(fitting2.TVtype, {'element', 'joint'}))
                error('gpuDKI:TVtype', 'fitting.TVtype must be ''element'' or ''joint'' (got ''%s'').', fitting2.TVtype);
            end
            if strcmpi(fitting2.TVtype, 'joint') && strcmpi(fitting2.solver, 'askadam')
                if ~isequal(sort(fitting2.regmap(:)), sort(gpuDKI.Wnames(:)))
                    error('gpuDKI:TVtypeRegmap', 'fitting.TVtype = ''joint'' needs fitting.regmap = ''W'' (the 15 kurtosis elements).');
                end
                if numel(unique(cellfun(@(l) l(1), fitting2.lambda))) > 1
                    error('gpuDKI:TVtypeLambda', 'fitting.TVtype = ''joint'' uses one lambda for the whole tensor.');
                end
            end
            if fitting2.TVnormalise && ~strcmpi(fitting2.solver, 'askadam')
                warning('gpuDKI:TVnormaliseSolver', 'fitting.TVnormalise is used by askadam only; ignored for mcmc.');
                fitting2.TVnormalise = false;
            end

        end

    end

end
