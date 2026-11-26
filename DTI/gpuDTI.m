classdef gpuDTI < handle
% Kwok-Shing Chan @ MGH
% kchan2@mgh.harvard.edu
% Date created: 23 November 2026
% Date modified: 25 November 2026 (opt-in free-water elimination, fitting.freeWater)

    properties (GetAccess = public, SetAccess = protected)
    % ===== MODEL PARAMETER CONTRACT =====
    % Default parametrisation (fitting.tensorParam = 'elements'):
    % S0        : signal at b = 0; fitted relative to the mean b = 0 signal, returned in data units
    % Dxx..Dyz  : the 6 unique diffusion tensor elements [um2/ms], image (voxel-axis) frame of the b-vectors
    % noise     : noise (mcmc only)
    % Option fitting.tensorParam = 'MDdeviatoric' (see contract): S0, MD, dDxx, dDyy, Dxy, Dxz, Dyz, noise with
    % MD = trace/3, dDxx = Dxx - MD, dDyy = Dyy - MD (so Dzz = MD - dDxx - dDyy); MD is then a sampled parameter
    % (e.g. for a population prior on MD with mcmc_bayes).
    %
    % modelParams{k} <-> ub(k) <-> lb(k) <-> startPoint(k) <-> step(k)
    % These five arrays MUST stay the same length and index-aligned.
    % Mutate only as a set, via updateProperty() - never assign into a
    % single element from outside the class, or these will desync.
    %
    % 'noise' is solver-conditional (mcmc only) and is kept LAST so that
    % updateProperty() can strip it by name without hardcoding an index.
    % Option fitting.freeWater = true (free-water elimination, Hoy et al. 2014, NeuroImage 103:323-333) adds fw, the
    % volume fraction of an isotropic free-water compartment with the fixed diffusivity fitting.Diso (default 3.0
    % um2/ms), before noise: S = S0 [(1 - fw) exp(-b g'Dg) + fw exp(-b Diso)]; D is then the tissue tensor.
    % Positive definiteness is not enforced (diagonal elements >= 0 only): out.<estimate>.derived.nonPSD (e.g.
    % out.final.derived.nonPSD) flags voxels with a negative eigenvalue.
        modelParams     = { 'S0'; 'Dxx'; 'Dyy'; 'Dzz'; 'Dxy'; 'Dxz'; 'Dyz'; 'noise'};
        ub              = [    2;     4;     4;     4;     2;     2;     2;       1];
        lb              = [    0;     0;     0;     0;    -2;    -2;    -2;   0.001];
        startPoint      = [    1;   0.8;   0.8;   0.8;     0;     0;     0;    0.05];
        step            = [ 0.01;  0.02;  0.02;  0.02;  0.02;  0.02;  0.02;   0.005];

    end

    properties
    % ===== USER-TUNABLE OPTIONS =====
    % Freely settable by users before fitting; no coupling between these.
        thres_bkg   = 0.01;     % voxels whose mean b = 0 signal is below thres_bkg * (99th percentile) are excluded

        epsilon     = utils.epsilon;

    end

    properties (GetAccess = public, SetAccess = protected)
    % ===== ACQUISITION PARAMETERS =====
    % Set once in the constructor from user-provided acquisition info.
    % Read-only after construction.
        b;          % [Nb,1] b-values [ms/um2]
        g;          % [Nb,3] unit gradient directions (zeros where b = 0)
    end

    properties (GetAccess = public, SetAccess = protected)
    % ===== MODEL OPTION (set by updateProperty from fitting.freeWater / fitting.Diso) =====
        Diso = 3.0; % [um2/ms] diffusivity of the free-water compartment
    end

    methods

        % constructuor
        function this = gpuDTI(b, bvec)
        % Diffusion tensor imaging (DTI) model, fitted to the signal (not its logarithm)
        %   S(b,g) = S0 * exp(-b * g' D g)
        % Basser PJ, Mattiello J, LeBihan D. MR diffusion tensor spectroscopy and imaging. Biophys J 1994;66:259-267.
        % DOI: 10.1016/S0006-3495(94)80775-1
        %
        % obj = gpuDTI(b, bvec)
        %       output:
        %           - obj: object of a fitting class
        %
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
                error('gpuDTI:bval', 'b-values must be finite and non-negative [ms/um2].');
            end
            if max(b) > 20
                error('gpuDTI:bval', ['The largest b-value is %g: b must be in ms/um2 (1000 s/mm2 = 1 ms/um2). ' ...
                                      'Divide b in s/mm2 by 1000.'], max(b));
            end
            bvec = double(bvec);
            if size(bvec,1) ~= 3 && size(bvec,2) == 3; bvec = bvec.'; end
            if size(bvec,1) ~= 3 || size(bvec,2) ~= numel(b)
                error('gpuDTI:bvec', 'bvec must be [3,Nb] (or [Nb,3]) with Nb = numel(b) = %d.', numel(b));
            end
            nrm         = sqrt(sum(bvec.^2, 1));
            isDW        = b(:).' > 0;
            if any(isDW & ~(nrm > 0)) || ~all(isfinite(bvec(:)))
                error('gpuDTI:bvec', 'Every volume with b > 0 needs a finite, non-zero gradient direction.');
            end
            g           = bvec ./ max(nrm, eps);
            g(:, ~isDW) = 0;
            % the 6 tensor elements must be identifiable: rank of the b-matrix design
            X = [ones(numel(b),1), gpuDTI.bmatrix(b, g.')];
            if ~any(~isDW) || rank(X) < 7
                error('gpuDTI:design', ['DTI needs b = 0 volume(s) and at least 6 non-collinear gradient directions ' ...
                                        '(rank of the b-matrix design is %d, need 7).'], rank(X));
            end
            this.b = single(b);
            this.g = single(g.');

        end

        % update properties according to the solver and the tensor parametrisation
        function this = updateProperty(this, fitting)
        % Sets the parameter contract from fitting.tensorParam ('elements' | 'MDdeviatoric'), then drops 'noise'
        % unless the solver is mcmc. Idempotent: the contract is rebuilt each time.

            if ~isfield(fitting,'tensorParam'); fitting.tensorParam = 'elements'; end
            C = gpuDTI.contract(fitting.tensorParam);
            % opt-in free-water compartment: fw before noise
            if isfield(fitting, 'freeWater') && fitting.freeWater
                n = numel(C.modelParams);
                C.modelParams = [C.modelParams(1:n-1); {'fw'}; C.modelParams(n)];
                C.ub = [C.ub(1:n-1); 1; C.ub(n)]; C.lb = [C.lb(1:n-1); 0; C.lb(n)];
                C.startPoint = [C.startPoint(1:n-1); 0.1; C.startPoint(n)]; C.step = [C.step(1:n-1); 0.02; C.step(n)];
                if isfield(fitting, 'Diso'); this.Diso = fitting.Diso; end
            end
            this.modelParams    = C.modelParams;
            this.ub             = C.ub;
            this.lb             = C.lb;
            this.startPoint     = C.startPoint;
            this.step           = C.step;

            % property change in related to solver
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
            disp('Diffusion tensor imaging (DTI), signal-domain fit');
            disp('================================================');

            disp('----------------')
            disp('Data Information');
            disp('----------------')
            bu = unique(round(double(this.b), 4));
            fprintf('b-values (ms/um2)              : [%s] \n', num2str(bu.',' %.3f'));
            fprintf('Number of volumes              : %d (%d with b > 0)\n', numel(this.b), nnz(this.b > 0));
            if any(strcmp(this.modelParams, 'fw')); fprintf('Free-water compartment         : on (Diso = %.2f um2/ms)\n', this.Diso); end

        end

        %% higher-level data fitting functions

        % This is a wrapper of the 'fit' function.
        % The main purpose of this function is to handle memory issue and ensure the input data is correct for 'fit'
        function  [out] = estimate(this, data, mask, extraData, fitting, pars0)
        % Input data are expected in multi-dimensional image
        %
        % Input
        % -----------
        % data      : 4D DWI, [x,y,z,dwi], one volume per entry of b / bvec (constructor), same order. Real-valued data
        %             may be negative (e.g. phase-corrected real DWI): the fit uses the signal, not its logarithm
        % mask      : 3D signal mask, [x,y,z]
        % extradata : not used, kept for the common interface ([] is fine; extraData.noiseSigma / .priorLabels for
        %             mcmc_bayes)
        % fitting   : fitting algorithm parameters
        %   .solver         : 'askadam' (default) | 'mcmc'
        %   .tensorParam    : 'elements' (default; S0, Dxx, Dyy, Dzz, Dxy, Dxz, Dyz) | 'MDdeviatoric' (S0, MD, dDxx,
        %                     dDyy, Dxy, Dxz, Dyz)
        %   .start          : starting points, 'prior' (default, weighted log-linear fit of the positive signal; with
        %                     freeWater, the grid search over fw of Hoy et al. 2014) | 'default' | 1xM array
        %   .freeWater      : false (default) | true: free-water elimination, an isotropic compartment with the fixed
        %                     diffusivity .Diso (default 3.0 um2/ms) and the volume fraction fw (out.<estimate>.fw); the
        %                     tensor and its metrics are then those of the tissue. Needs at least two b > 0 shells.
        %   .mdreg          : (freeWater) voxels whose single-tensor MD (weighted log-linear fit) exceeds mdreg
        %                     [um2/ms] are treated as free water: fw = 1, tissue tensor 0, flagged in
        %                     out.<estimate>.derived.freeWaterOnly (as DIPY fwdti); default 2.7, Inf to switch off.
        %                     In such voxels the model is degenerate (an isotropic tissue tensor with MD near Diso fits
        %                     as well as fw = 1).
        %   .tol            : askadam stop when the loss is below tol; default 0 here (the normalised L2 loss is
        %                     below askadam's generic 1e-3 from the start at a b = 0 SNR above ~30)
        %   (see askadam/mcmc for the solver options; fitting.mcmcClass = 'mcmc_bayes' for the experimental Bayesian
        %    priors)
        % pars0     : structure of starting points, one field per model parameter (optional)
        %
        % Output
        % -----------
        % out       : output structure contains all parameter estimation results
        %   .signalScale : 3D map, mean b = 0 signal used to normalise the data for the fit; S0 is returned in data
        %                  units (out.S0Units = 'data')
        %   .mask        : final signal mask
        %   .<estimate>.derived : tensor metrics of each point estimate (out.final.derived and out.min.derived for
        %                  askadam; out.mean/.median/.mode.derived for mcmc, as requested in fitting.metric): MD, AD,
        %                  RD [um2/ms], FA, V1, V2, V3 [x,y,z,3], eigenvalues L [x,y,z,3], the 6 elements, nonPSD (a negative
        %                  eigenvalue). For mcmc these are functions of the posterior summary of the tensor
        %                  parameters, not posterior summaries of the metrics.
        %

            % display basic info
            this.display_data_model_info;

            % if no extraData input at all (not even empty) then assume none
            if nargin < 4; extraData    = []; end
            if nargin < 5; fitting      = struct(); end

            % get all fitting algorithm parameters
            fitting = this.check_set_default(fitting);
            this    = this.updateProperty(fitting);          % parameter names of the chosen parametrisation
            if fitting.freeWater && numel(unique(round(double(this.b(this.b > 0)), 1))) < 2
                error('gpuDTI:freeWaterShells', 'fitting.freeWater needs at least two b > 0 shells (b-values differing by >= 0.1 ms/um2).');
            end
            [extraData, voxelMaps] = mcmc_bayes.take_voxel_maps(extraData);    % extraData.noiseSigma/.priorLabels (mcmc_bayes per-voxel inputs), not seen by FWD

            %%%%%%%%%%%%%%%% Step 1: Validate all input data %%%%%%%%%%%%%%%%
            % if no pars input at all (not even empty) then use prior
            if nargin < 6; pars0        = []; end

            if size(data,4) ~= numel(this.b)
                error('gpuDTI:dataSize', 'The data have %d volumes but the object has %d b-values.', size(data,4), numel(this.b));
            end
            if ~isreal(data)
                error('gpuDTI:complexData', 'The data must be real-valued (magnitude, or phase-corrected real).');
            end

            % convert datatype to single or logical, normalise by the mean b = 0 signal
            data    = single(data);
            mask    = mask >0;
            [data, mask, signalScale] = this.prepare_data(data, mask);
            if ~isempty(pars0); for km = 1:numel(this.modelParams); pars0.(this.modelParams{km}) = single(pars0.(this.modelParams{km})); end; end

            %%%%%%%%%%%%%%%% End Step 1 %%%%%%%%%%%%%%%%

            %%%%%%%%%%%%%%%% Step 2: Memory management %%%%%%%%%%%%%%%%

            % --- [Experimental] estimate memory usage using a small batch of data size ---
            % this method tends to be more conservative than the actual memory ussage
            fitting = mcmc_bayes.voxel_maps_to_fitting(fitting, voxelMaps, mask, signalScale);   % -> fitting.ricianSigma (fitted-data units), fitting.prior.hierarchical.labels
            [seg,NSegment] = utils.find_optimal_segment_3D(this, data, mask, fitting, extraData);
            % priors coupling voxels (free hierarchical, MRF) need the whole volume in one call
            if strcmpi(fitting.solver,'mcmc') && strcmpi(fitting.mcmcClass,'mcmc_bayes') && NSegment > 1 && mcmc_bayes.needs_single_segment(fitting)
                error('gpuDTI:singleSegment', ...
                    ['The mcmc_bayes prior couples voxels (free hierarchical or MRF) and needs the whole volume in one ' ...
                     'GPU call, but the data were divided into %d segments. Reduce the volume or use fixed hyperparameters.'], NSegment);
            end

            % parameter estimation
            out = [];
            for kseg = 1:NSegment

                if NSegment > 1
                    fprintf('Running #Segment = %d/%d \n',kseg,NSegment);
                    disp   ('------------------------')
                end

                % divide the data; fitRange includes halo slices (if any), ownedRange
                % is what this segment is responsible for writing back
                fitRange                        = seg(kseg).fit;
                ownedRange                      = seg(kseg).owned;
                [dataSeg, maskSeg,extraDataSeg,pars0Seg]    = this.slice_segment(data, mask, fitRange, extraData, pars0);

                % run fitting
                [outSeg] = this.fit(dataSeg,maskSeg,mcmc_bayes.slice_voxel_maps(fitting, fitRange, size(mask,1:3)),extraDataSeg,pars0Seg);

                % discard halo slices from this segment's output before restoring
                outSeg = utils.crop_segment_output(outSeg, seg(kseg));

                % restore 'out' structure from segment
                out = utils.restore_segment_structure(out,outSeg,ownedRange,kseg);

            end
            out.mask        = mask;
            out.signalScale = signalScale;
            out = utils.rescale_S0(out, signalScale, mask, fitting);     % S0 in data units

            % free water: voxels whose single-tensor MD exceeds mdreg are pure free water (fw = 1, tissue tensor 0)
            fwOnly = false(size(mask));
            if fitting.freeWater && isfinite(fitting.mdreg)
                fwOnly = this.single_tensor_md(data, mask) > fitting.mdreg & mask;
                switch fitting.solver; case 'askadam'; srcFW = {'final', 'min'}; case 'mcmc'; srcFW = {'mean', 'median', 'mode'}; end
                tensorNames = setdiff(this.modelParams, {'S0', 'fw', 'noise'});
                for ks = 1:numel(srcFW)
                    if isfield(out, srcFW{ks}) && isstruct(out.(srcFW{ks})) && isfield(out.(srcFW{ks}), 'fw')
                        out.(srcFW{ks}).fw(fwOnly) = 1;
                        for kt = 1:numel(tensorNames)
                            if isfield(out.(srcFW{ks}), tensorNames{kt}); out.(srcFW{ks}).(tensorNames{kt})(fwOnly) = 0; end
                        end
                    end
                end
                fprintf('Free water: %d voxels (%.1f%% of the mask) with single-tensor MD > %.2f um2/ms set to fw = 1.\n', nnz(fwOnly), 100 * nnz(fwOnly) / max(nnz(mask), 1), fitting.mdreg);
            end

            % tensor metrics of each point estimate: out.final/.min (askadam), out.mean/.median/.mode (mcmc)
            switch fitting.solver
                case 'askadam'
                    src = {'final', 'min'};
                case 'mcmc'
                    src = {'mean', 'median', 'mode'};
            end
            for ks = 1:numel(src)
                if isfield(out, src{ks}) && isstruct(out.(src{ks}))
                    out.(src{ks}).derived = gpuDTI.tensor_metrics(out.(src{ks}), mask);
                    if fitting.freeWater; out.(src{ks}).derived.freeWaterOnly = fwOnly; end
                    fprintf('Tensor metrics in out.%s.derived: %.2f%% of the masked voxels have a negative eigenvalue (nonPSD).\n', ...
                        src{ks}, 100 * nnz(out.(src{ks}).derived.nonPSD & mask) / max(nnz(mask), 1));
                end
            end
            %%%%%%%%%%%%%%%% End Step 2 %%%%%%%%%%%%%%%%

            % save the estimation results if the output filename is provided
            switch fitting.solver
                case 'askadam'
                    askadam.save_askadam_output(fitting.outputFilename,out)
                case 'mcmc'
                    mcmc.save_mcmc_output(fitting.outputFilename,out)
            end

        end

        % Data fitting function
        function [out] = fit(this,data,mask,fitting, extraData, pars0)
        %
        % Input
        % -----------
        % data      : 4D DWI normalised by the mean b = 0 signal, [x,y,z,dwi]
        % mask      : 3D signal mask, [x,y,z]
        % fitting   : fitting algorithm parameters (see estimate, askadam and mcmc)
        % pars0     : structure variable of starting points of fitting (optional)
        %
        % Output
        % -----------
        % out       : output structure of askadam or mcmc
        %

            % check GPU
            gpool = gpuDevice;

            % check image size
            dims = size(data,1:3);

            %%%%%%%%%%%%%%%%%%%% Step 1. Validate and parse input %%%%%%%%%%%%%%%%%%%%
            if nargin < 3 || isempty(mask); mask = ones(dims,'logical'); end % if no mask input then fit everthing
            if nargin < 4; fitting = struct(); end
            if nargin < 5; extraData = []; end %#ok<NASGU>

            % get all fitting algorithm parameters
            fitting                 = this.check_set_default(fitting);
            % determine fitting parameters
            this                    = this.updateProperty(fitting);
            fitting.modelParams     = this.modelParams;
            % set fitting boundary if no input from user
            if isempty( fitting.ub); fitting.ub = this.ub(1:numel(fitting.modelParams)); end
            if isempty( fitting.lb); fitting.lb = this.lb(1:numel(fitting.modelParams)); end

            % set initial tarting points
            if nargin < 6; pars0 = []; % no initial starting points
            else
                if ~isempty(pars0); for km = 1:numel(this.modelParams); pars0.(this.modelParams{km}) = single(pars0.(this.modelParams{km})); end; end
            end

            %%%%%%%%%%%%%%%%%%%% End 1 %%%%%%%%%%%%%%%%%%%%

            %%%%%%%%%%%%%%%%%%%% 2. Setting up all necessary data, run askadam and get all output %%%%%%%%%%%%%%%%%%%%
            % 2.1 setup fitting weights (uniform)
            w = ones(size(data),'single');

            % 2.2 estimate prior if needed
            if isempty(pars0);  pars0 = this.determine_x0(data,mask,fitting); end

            % 2.3 optimisation main
            switch fitting.solver
                case 'askadam'
                    out         = askadam().optimisation(data, mask, w, pars0, fitting, @this.FWD, fitting.solver, fitting);
                case 'mcmc'
                    fitting.xStepSize = this.step;

                    out         = feval(fitting.mcmcClass).optimisation(data, mask, w, pars0, fitting, @this.FWD, fitting.solver, fitting);
            end
            %%%%%%%%%%%%%%%%%%%% End 2 %%%%%%%%%%%%%%%%%%%%

            disp('The estimation is completed.');

            % clear GPU
            reset(gpool)

        end

        %% Data preparation

        % normalise by the mean b = 0 signal; exclude NaN/Inf and background voxels
        function [data, mask, signalScale] = prepare_data(this, data, mask)
        % For real-valued data the b = 0 mean can be small or negative where the signal is nulled (e.g. inversion
        % recovery): such voxels fall below the threshold and are excluded.

            [data, mask]    = utils.remove_img_naninf(data, mask);

            isB0            = this.b == min(this.b);
            signalScale     = mean(data(:,:,:,isB0), 4);
            v               = sort(signalScale(mask));      % 99th percentile without the Statistics toolbox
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

        % determine how the starting points will be set up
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
                        % use fixed points
                        fprintf('Using default starting points for all voxels at [%s]: [%s]\n', cell2str(this.modelParams),replace(num2str(this.startPoint(:).',' %.2f'),' ',','));
                        x0 = utils.initialise_x0(dims,this.modelParams,this.startPoint);

                    otherwise
                        error('gpuDTI:start', 'fitting.start must be ''prior'', ''default'' or a numeric array (got ''%s'').', fitting.start);
                end
            else
                % user defined starting point
                x0 = fitting.start(:);
                fprintf('Using user-defined starting points for all voxels at [%s]: [%s]\n',cell2str(this.modelParams),replace(num2str(x0(:).',' %.2f'),' ',','));
                x0 = utils.initialise_x0(dims,this.modelParams,x0);

            end

            % make sure the input is bounded
            x0 = mcmc.set_boundary(x0,fitting.ub,fitting.lb);

            fprintf('Estimation lower bound [%s]: [%s]\n',      cell2str(this.modelParams),replace(num2str(fitting.lb(:).',' %.2f'),' ',','));
            fprintf('Estimation upper bound [%s]: [%s]\n',      cell2str(this.modelParams),replace(num2str(fitting.ub(:).',' %.2f'),'  ',','));
            disp('---------------');
        end

        % weighted log-linear fit of the positive signal for starting points
        function pars0 = estimate_prior(this, y, mask, fitting)
        % log S = log S0 - b g'Dg, weighted least squares with weights S^2 (Salvador et al. 2005); non-positive
        % measurements get weight 0 (their logarithm is undefined). Voxels where the fit fails keep the default
        % starting point.

            disp('Estimate starting points using a weighted log-linear fit of the positive signal ...')

            dims    = size(mask,1:3);
            Nv      = prod(dims);
            Nb      = numel(this.b);
            S       = double(reshape(y, Nv, Nb).');                 % [Nb, Nv]
            X       = [ones(Nb,1), gpuDTI.bmatrix(double(this.b), double(this.g))];     % [Nb, 7]

            Xo      = zeros(Nb, 49);
            for i = 1:7; for j = 1:7; Xo(:, (j-1)*7 + i) = X(:,i) .* X(:,j); end; end
            fwOn    = any(strcmp(this.modelParams, 'fw'));
            if ~fwOn
                [beta, W] = gpuDTI.wlls(S, X, Xo);
            else
                % free water (Hoy et al. 2014): for each fw on a grid, remove the water signal (S0 = 1 after the
                % normalisation by the b = 0 signal), fit the tissue tensor by weighted log-linear least squares and
                % keep the fw with the smallest residual of the two-compartment signal; then a finer grid around it
                Ew      = exp(-double(this.b(:)) * this.Diso);                  % [Nb,1]
                best    = inf(1, Nv); beta = zeros(7, Nv); fw = zeros(1, Nv); W = zeros(size(S));
                for grid = 1:2
                    if grid == 1; F = repmat((0:0.05:0.95).', 1, Nv); else; F = min(max(fw + (-0.04:0.01:0.04).', 0), 0.99); end
                    for k = 1:size(F, 1)
                        f   = F(k, :);
                        St  = (S - f .* Ew) ./ (1 - f);                          % tissue signal
                        [bk, Wk] = gpuDTI.wlls(St, X, Xo);
                        S0k = exp(bk(1, :));
                        pred = S0k .* ((1 - f) .* exp(X(:, 2:7) * bk(2:7, :)) + f .* Ew);
                        res = sum((pred - S).^2, 1); res(~all(isfinite(bk), 1)) = inf;
                        upd = res < best; best(upd) = res(upd); beta(:, upd) = bk(:, upd); fw(upd) = f(upd); W(:, upd) = Wk(:, upd);
                    end
                end
                fprintf('Free-water start (grid over fw): median fw %.3f in the mask.\n', median(fw(mask(:).'), 'omitnan'));
            end

            el      = beta(2:7, :);
            S0      = exp(beta(1, :));
            ok      = all(isfinite(beta), 1) & mask(:).' & sum(W > 0, 1) >= 7;


            % in the parameter order of the chosen parametrisation
            if ~isfield(fitting,'tensorParam'); fitting.tensorParam = 'elements'; end
            switch lower(fitting.tensorParam)
                case 'elements'
                    P = [S0; el];
                case 'mddeviatoric'
                    MD = mean(el(1:3, :), 1);
                    P = [S0; MD; el(1,:) - MD; el(2,:) - MD; el(4:6, :)];
            end
            if fwOn; P = [P; fw]; end
            np      = numel(this.modelParams) - any(strcmp(this.modelParams, 'noise'));
            pars    = repmat(this.startPoint(1:np), 1, Nv);
            pars(:, ok) = P(:, ok);
            fprintf('Log-linear start: %d of %d masked voxels fitted, the rest at the default start.\n', nnz(ok), nnz(mask));

            % bound and reshape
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

        % MD of a single-tensor weighted log-linear fit (normalised data [x,y,z,Nb]), for fitting.mdreg
        function md = single_tensor_md(this, y, mask)
            dims = size(mask, 1:3); Nv = prod(dims); Nb = numel(this.b);
            X    = [ones(Nb,1), gpuDTI.bmatrix(double(this.b), double(this.g))];
            Xo   = zeros(Nb, 49); for i = 1:7; for j = 1:7; Xo(:, (j-1)*7 + i) = X(:,i) .* X(:,j); end; end
            beta = gpuDTI.wlls(double(reshape(y, Nv, Nb).'), X, Xo);
            md   = reshape(mean(beta(2:4, :), 1), dims);
            md(~isfinite(md)) = 0;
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
        function s = FWD(this, pars, solver, fitting) 
        % pars fields are [1,Nv] (askadam, mcmc 'MH') or [1,Nv,Nwalker] (mcmc 'ensemble');
        % s is [Nb,Nv] or [Nb,Nv,Nwalker] accordingly. The parametrisation is read from the field names (MD present:
        % 'MDdeviatoric'). Without S0 (e.g. mcmc_bayes with S0Param = 'S0') the amplitude is 1.

            if isfield(pars,'S0'); S0 = pars.S0; else; S0 = 1; end
            if isfield(pars,'MD')
                Dxx = pars.MD + pars.dDxx;
                Dyy = pars.MD + pars.dDyy;
                Dzz = pars.MD - pars.dDxx - pars.dDyy;
            else
                Dxx = pars.Dxx; Dyy = pars.Dyy; Dzz = pars.Dzz;
            end

            gx = this.g(:,1); gy = this.g(:,2); gz = this.g(:,3);       % [Nb,1]
            q  = gx.^2 .* Dxx + gy.^2 .* Dyy + gz.^2 .* Dzz + ...
                 2 .* gx .* gy .* pars.Dxy + 2 .* gx .* gz .* pars.Dxz + 2 .* gy .* gz .* pars.Dyz;
            if isfield(pars, 'fw')
                s  = S0 .* ((1 - pars.fw) .* exp(-this.b .* q) + pars.fw .* exp(-this.b .* this.Diso));
            else
                s  = S0 .* exp(-this.b .* q);
            end

        end

    end

    methods(Static)

        %% Utility

        % parameter contract of each parametrisation (noise last)
        function C = contract(tensorParam)
            switch lower(tensorParam)
                case 'elements'
                    C.modelParams   = { 'S0'; 'Dxx'; 'Dyy'; 'Dzz'; 'Dxy'; 'Dxz'; 'Dyz'; 'noise'};
                    C.ub            = [    2;     4;     4;     4;     2;     2;     2;       1];
                    C.lb            = [    0;     0;     0;     0;    -2;    -2;    -2;   0.001];
                    C.startPoint    = [    1;   0.8;   0.8;   0.8;     0;     0;     0;    0.05];
                    C.step          = [ 0.01;  0.02;  0.02;  0.02;  0.02;  0.02;  0.02;   0.005];
                case 'mddeviatoric'
                    C.modelParams   = { 'S0';  'MD'; 'dDxx'; 'dDyy'; 'Dxy'; 'Dxz'; 'Dyz'; 'noise'};
                    C.ub            = [    2;     4;      2;      2;     2;     2;     2;       1];
                    C.lb            = [    0;     0;     -2;     -2;    -2;    -2;    -2;   0.001];
                    C.startPoint    = [    1;   0.8;      0;      0;     0;     0;     0;    0.05];
                    C.step          = [ 0.01;  0.02;   0.02;   0.02;  0.02;  0.02;  0.02;   0.005];
                otherwise
                    error('gpuDTI:tensorParam', 'fitting.tensorParam must be ''elements'' or ''MDdeviatoric'' (got ''%s'').', tensorParam);
            end
        end

        % weighted log-linear least squares per voxel: log S = X beta with weights S^2 (Salvador et al. 2005);
        % non-positive measurements get weight 0. S [Nb,Nv], X [Nb,7], Xo [Nb,49] (products of the columns of X).
        function [beta, W] = wlls(S, X, Xo)
            Nv      = size(S, 2);
            W       = max(S, 0).^2;                                  % [Nb, Nv]
            L       = log(max(S, realmin));  L(S <= 0) = 0;
            M       = reshape(Xo.' * W, 7, 7, Nv);                   % X' W X per voxel
            r       = reshape(X.' * (W .* L), 7, 1, Nv);             % X' W log S per voxel
            ridge   = 1e-8 * max(reshape(M(1,1,:), 1, []), eps);
            M       = M + reshape(ridge, 1, 1, Nv) .* eye(7);
            beta    = reshape(pagemldivide(M, r), 7, Nv);           % [log S0; Dxx Dyy Dzz Dxy Dxz Dyz]
        end

        % b-matrix design (without the intercept): log S = log S0 + bmatrix * [Dxx Dyy Dzz Dxy Dxz Dyz]'
        function B = bmatrix(b, g)
        % b [Nb,1] ms/um2, g [Nb,3]
            b = b(:);
            B = -b .* [g(:,1).^2, g(:,2).^2, g(:,3).^2, 2*g(:,1).*g(:,2), 2*g(:,1).*g(:,3), 2*g(:,2).*g(:,3)];
        end

        % tensor metrics from a structure of parameter maps (either parametrisation)
        function T = tensor_metrics(est, mask)
        % est  : structure with S0 and the 6 elements (Dxx..Dyz) or MD, dDxx, dDyy, Dxy, Dxz, Dyz, maps [x,y,z]
        % mask : (optional) 3D mask; voxels outside are 0
        % T    : MD, AD, RD [um2/ms], FA, V1, V2, V3 [x,y,z,3] (unit eigenvectors of L(1), L(2), L(3), sign
        %        arbitrary), L [x,y,z,3] (eigenvalues, descending),
        %        Dxx..Dyz, nonPSD (smallest eigenvalue < 0)
            if isfield(est,'MD')
                Dxx = est.MD + est.dDxx; Dyy = est.MD + est.dDyy; Dzz = est.MD - est.dDxx - est.dDyy;
            else
                Dxx = est.Dxx; Dyy = est.Dyy; Dzz = est.Dzz;
            end
            Dxy = est.Dxy; Dxz = est.Dxz; Dyz = est.Dyz;
            dims = size(Dxx, 1:3); Nv = prod(dims);
            if nargin < 2 || isempty(mask); mask = true(dims); end
            v   = @(a) reshape(double(gather(a)), 1, 1, Nv);
            D   = [v(Dxx) v(Dxy) v(Dxz); v(Dxy) v(Dyy) v(Dyz); v(Dxz) v(Dyz) v(Dzz)];       % [3,3,Nv]
            D(~isfinite(D)) = 0;
            [V, E] = pageeig(D);                                                            % symmetric: real
            V   = real(V);
            ev  = real([reshape(E(1,1,:), 1, Nv); reshape(E(2,2,:), 1, Nv); reshape(E(3,3,:), 1, Nv)]);   % [3,Nv]
            [ev, o] = sort(ev, 1, 'descend');
            Vs  = zeros(3, Nv, 3);                                                          % [component, voxel, eigenvector]
            for j = 1:3
                idx = sub2ind([3 Nv], o(j,:), 1:Nv);
                for k = 1:3; Vk = reshape(V(k,:,:), 3, Nv); Vs(k,:,j) = Vk(idx); end
            end
            md  = mean(ev, 1);
            fa  = sqrt(1.5 * sum((ev - md).^2, 1) ./ max(sum(ev.^2, 1), eps));
            r   = @(a) reshape(single(a), dims) .* mask;
            T.MD    = r(md);
            T.AD    = r(ev(1,:));
            T.RD    = r(mean(ev(2:3,:), 1));
            T.FA    = r(fa);
            T.L     = reshape(single(ev.'), [dims 3]) .* mask;
            T.V1    = reshape(single(Vs(:,:,1).'), [dims 3]) .* mask;
            T.V2    = reshape(single(Vs(:,:,2).'), [dims 3]) .* mask;
            T.V3    = reshape(single(Vs(:,:,3).'), [dims 3]) .* mask;
            T.Dxx = r(v(Dxx)); T.Dyy = r(v(Dyy)); T.Dzz = r(v(Dzz)); T.Dxy = r(v(Dxy)); T.Dxz = r(v(Dxz)); T.Dyz = r(v(Dyz));
            T.nonPSD = reshape(ev(3,:) < 0, dims) & mask;
        end

        % check and set default fitting algorithm parameters
        function fitting2 = check_set_default(fitting)
            % get basic fitting setting check
            if ~isfield(fitting,'solver');      fitting.solver = 'askadam';        end
            if strcmpi(fitting.solver,'askadam')
                fitting2 = askadam.check_set_default_basic(fitting);
                if ~isfield(fitting,'initialLearnRate'); fitting2.initialLearnRate = 3e-3; end   % askadam: per-model learning-rate study (docs: askadam learning rate)
                if ~isfield(fitting,'decayRate');        fitting2.decayRate        = 0; end
                if ~isfield(fitting,'parameterTransform'); fitting2.parameterTransform = 'linear'; end   % askadam: same accuracy as 'sigmoid' at convergence, faster (docs: askadam parameter transform)
                if ~isfield(fitting,'tol');                fitting2.tol = 0;                end   % askadam's 1e-3 is an absolute loss: the normalised L2 loss is below it at SNR > ~30
                if ~isfield(fitting,'convergenceGradTol'); fitting2.convergenceGradTol = 0; end   % absolute; too large for the normalised L2 loss

                if ~isfield(fitting,'regmap');      fitting2.regmap = {'S0'};           end

                if ~iscell(fitting2.regmap)
                    fitting2.regmap = cellstr(fitting2.regmap);
                end

            else
                fitting2                = mcmc.check_set_default_basic(fitting);
                % sampler class: 'mcmc' (default) or the experimental 'mcmc_bayes'
                if ~isfield(fitting,'mcmcClass');   fitting2.mcmcClass = 'mcmc';    end
                fitting2.lossFunction   = [];
            end

            % get customised fitting setting check
            if ~isfield(fitting,'start');       fitting2.start       = 'prior';     end
            if ~isfield(fitting,'tensorParam'); fitting2.tensorParam = 'elements';  end
            gpuDTI.contract(fitting2.tensorParam);      % validates the option
            if ~isfield(fitting,'freeWater');   fitting2.freeWater   = false;       end
            if ~isfield(fitting,'Diso');        fitting2.Diso        = 3.0;         end
            if ~isfield(fitting,'mdreg');       fitting2.mdreg       = 2.7;         end
            if ~(islogical(fitting2.freeWater) || isnumeric(fitting2.freeWater)) || ~isscalar(fitting2.freeWater)
                error('gpuDTI:freeWater', 'fitting.freeWater must be true or false.');
            end
            fitting2.freeWater = logical(fitting2.freeWater);
            if ~isscalar(fitting2.Diso) || fitting2.Diso <= 0
                error('gpuDTI:Diso', 'fitting.Diso must be a positive scalar (um2/ms).');
            end

        end

    end

end
