classdef gpuMCRMWI < handle
% Kwok-Shing Chan @ MGH
% kchan2@mgh.harvard.edu
%
% Solvers: askadam.m and mcmc.m (MH; fitting.mcmcClass = 'mcmc_bayes' for the Bayesian options).
% MCMC on complex data samples the per-flip-angle background-frequency offset as dfreqBKG1..dfreqBKGN.
% The MH sampler mixes poorly for this model (17 parameters, strongly coupled): check out.diagnostics.rhat.
% Opt-in priors (askadam only, off by default): fitting.HCFMprior pulls freqMW/freqIW towards the hollow-cylinder
% fibre model prediction at the current g-ratio (orientation-averaged, or with extraData.theta/.ff); fitting.R2sEWgeIW
% penalises R2*IW > R2*EW (swapped intra-/extra-axonal pools); fitting.GaussianPrior pulls chosen parameters towards
% data-driven (two-step, optionally per label) or user centres. Options in fit(); maths and guidance in the online docs
% (supported models > gpuMCRMWI > Optional priors).
%
% Date created: 22 September 2024
% Date modified: 19 November 2026

    properties (GetAccess = public, SetAccess = protected)
    % ===== MODEL PARAMETER CONTRACT =====
    % S0        : T1w signal [a.u.] 
    % MWF       : myelin water fraction [0,1]
    % IWF       : intracellular volume ratio (=Vic or ICVF in DWI) [0,1]
    % R1IEW     : R1* IEW [1/s]
    % kIEWM     : exchange rate from IEW to myelin [1/s] 
    % R2sMW     : R2* MW [1/s]
    % R2sIW     : R2* IW [1/s] 
    % R2sEW     : R2* EW [1/s] 
    % freqMW    : frequency MW [ppm]
    % freqIW    : frequency IW [ppm]
    % dfreqBKG  : background frequency in addition to the one provided [ppm]
    % dpini     : B1 phase offset in addition to the one provided [rad]
    % noise     : noise
    %
    % modelParams{k} <-> ub(k) <-> lb(k) <-> startPoint(k) <-> step(k)
    % These five arrays MUST stay the same length and index-aligned.
    % Mutate only as a set, via updateProperty() - never assign into a
    % single element from outside the class, or these will desync.
    %
    % 'noise' is solver-conditional (mcmc only) and is kept LAST so that
    % updateProperty() can strip it by name without hardcoding an index,
    % and fit() (~line 521) can locate it via this.modelParams{end}. Any
    % future solver-conditional parameter should likewise go last.
        modelParams     = { 'S0';   'MWF';  'IWF'; 'R1IEW'; 'kIEWM'; 'R2sMW'; 'R2sIW'; 'R2sEW'; 'freqMW';'freqIW';'dfreqBKG';'dpini';'noise'};
        ub              = [    2;     0.3;      1;       2;      10;     200;      50;      50;     0.25;    0.05;       0.4;   pi/2;    0.1];
        lb              = [ 1e-8;    1e-8;   1e-8;     1/3;    1e-8;      50;1/150e-3;1/150e-3;    -0.05;    -0.1;      -0.4;  -pi/2;  0.001];
        startPoint      = [    1;     0.1;    0.6;       1;       1;     100;      15;      21;     0.04;    1e-8;      1e-8;   1e-8;  0.005];
        step            = [  0.1;   0.015;   0.05;     0.1;       1;      10;     3.5;     3.5;     0.02;    0.01;      0.05;  0.075;  0.005];
    end

    properties
    % ===== USER-TUNABLE OPTIONS =====
    % Freely settable by users before fitting; no coupling between these.
        thres_similarity    = 0.1; 
        thres_impossible    = 0.1;
        thres_bkg           = 0.01;

        thres_R2star    = 2;
        thres_T1        = 3.1;    % s, upper bound

        seed = 48463;   % for reproducible random number generation

        epsilon = utils.epsilon;

        freq_EW = 0;
    end

    properties (GetAccess = public, SetAccess = protected)
    % ===== ACQUISITION PARAMETERS =====
    % Set once in the constructor from user-provided acquisition info.
    % Read-only after construction.
        te;
        tr;
        fa;

        B0      = 3;            % T
        x_i     = -0.1;         % ppm
        x_a     = -0.1;         % ppm
        E       = 0.02;         % ppm
        rho_mw  = 0.36/0.86;    % ratio
        B0dir   = [0;0;1];      % unit vector [x,y,z]
        t1_mw   = 234e-3;       % s
    end
    
    properties (Constant)
            gyro = 42.57747892;
    end
    
    methods

        % constructuor
        function this = gpuMCRMWI(te,tr,fa,fixed_params)
        % MCR-MWI
        % obj = gpuNEXI(b, Delta, Nav)
        %
        % Input
        % ----------
        % te        : Echo time [s]
        % tr        : repetition time [s]
        % fa        : flip angle [degree]
        % fixed_params: parameter to be fixed
        %       - x_i   : isotropic susceptibility of myelin [ppm]
        %       - x_a   : anisotropic susceptibility of myelin [ppm]
        %       - E     : exchange induced frequency shift [ppm]
        %       - rho_mw: myelin water proton ratio
        %       - B0    : main magnetic field strength [T]
        %       - B0dir : main magnetic field direction, [x,y,z]
        %       - t1_mw : myelin (water) T1 [s]
        %
        % Output
        % ----------
        % this      : object of a fitting class
        %
        % Author:
        %  Kwok-Shing Chan (kchan2@mgh.harvard.edu) 
        %  Copyright (c) 2023 Massachusetts General Hospital
        %
            
            this.te = single(te(:));
            this.tr = single(tr(:));
            this.fa = single(fa(:));
            % fixed tissue and scanner parameters
            if nargin == 4
                if isfield(fixed_params,'x_i');         this.x_i            = single(fixed_params.x_i);             end
                if isfield(fixed_params,'x_a');         this.x_a            = single(fixed_params.x_a);             end
                if isfield(fixed_params,'E');           this.E              = single(fixed_params.E);               end
                if isfield(fixed_params,'rho_mw');      this.rho_mw         = single(fixed_params.rho_mw);          end
                if isfield(fixed_params,'B0');          this.B0             = single(fixed_params.B0);              end
                if isfield(fixed_params,'B0dir');       this.B0dir          = single(fixed_params.B0dir);           end
                if isfield(fixed_params,'t1_mw');       this.t1_mw          = single(fixed_params.t1_mw);           end
                if isfield(fixed_params,'thres_R2star');this.thres_R2star   = single(fixed_params.thres_R2star);    end
                if isfield(fixed_params,'thres_T1');    this.thres_T1       = single(fixed_params.thres_T1);        end
            end
        end
        
        % update properties according to lmax
        function this = updateProperty(this, fitting)

            % property change in related to solver
            if ~strcmpi(fitting.solver,'mcmc')
                idx = find(ismember(this.modelParams,'noise'));
                this.modelParams(idx)       = [];
                this.lb(idx)                = [];
                this.ub(idx)                = [];
                this.startPoint(idx)        = [];
                this.step(idx)              = [];
            end

            if fitting.isComplex == 0
                for kpar = {'dfreqBKG','dpini'}
                    idx = find(ismember(this.modelParams,kpar));
                    this.modelParams(idx)    = [];
                    this.lb(idx)              = [];
                    this.ub(idx)              = [];
                    this.startPoint(idx)      = [];
                    this.step(idx)            = [];
                end
            end

            % DIMWI
            if fitting.DIMWI.isFitFreqIW == 0
                idx = find(ismember(this.modelParams,'freqIW'));
                this.modelParams(idx)    = [];
                this.lb(idx)              = [];
                this.ub(idx)              = [];
                this.startPoint(idx)      = [];
                this.step(idx)            = [];
            end

            if fitting.DIMWI.isFitFreqMW == 0
                idx = find(ismember(this.modelParams,'freqMW'));
                this.modelParams(idx)    = [];
                this.lb(idx)              = [];
                this.ub(idx)              = [];
                this.startPoint(idx)      = [];
                this.step(idx)            = [];
            end

            if fitting.DIMWI.isFitIWF == 0
                idx = find(ismember(this.modelParams,'IWF'));
                this.modelParams(idx)    = [];
                this.lb(idx)              = [];
                this.ub(idx)              = [];
                this.startPoint(idx)      = [];
                this.step(idx)            = [];
            end

            if fitting.DIMWI.isFitR2sEW == 0
                idx = find(ismember(this.modelParams,'R2sEW'));
                this.modelParams(idx)    = [];
                this.lb(idx)              = [];
                this.ub(idx)              = [];
                this.startPoint(idx)      = [];
                this.step(idx)            = [];
            end

            if fitting.isFitExchange == 0
                idx = find(ismember(this.modelParams,'kIEWM'));
                this.modelParams(idx)    = [];
                this.lb(idx)              = [];
                this.ub(idx)              = [];
                this.startPoint(idx)      = [];
                this.step(idx)            = [];
            end

            % MCMC on complex data: the samplers take one value per parameter and voxel, so the per-flip-angle
            % background-frequency offset dfreqBKG becomes Nfa scalar parameters dfreqBKG1..dfreqBKGN (same bounds,
            % start and step); FWD reassembles them and fit() returns the metric maps as dfreqBKG [x,y,z,Nfa]
            Nfa = numel(this.fa);
            if strcmpi(fitting.solver,'mcmc') && fitting.isComplex && Nfa > 1
                idx = find(strcmp(this.modelParams,'dfreqBKG'));
                if ~isempty(idx)
                    names = arrayfun(@(k) sprintf('dfreqBKG%d',k), (1:Nfa).', 'UniformOutput', false);
                    split = @(v) [v(1:idx-1); repmat(v(idx),Nfa,1); v(idx+1:end)];
                    this.modelParams    = [this.modelParams(1:idx-1); names; this.modelParams(idx+1:end)];
                    this.lb             = split(this.lb(:));
                    this.ub             = split(this.ub(:));
                    this.startPoint     = split(this.startPoint(:));
                    this.step           = split(this.step(:));
                end
            end

        end

        % display some info about the input data and model parameters
        function display_data_model_info(this)

            disp('================================');
            disp('MCR-(DI)MWI with askAdam solver');
            disp('================================');
            
            disp('----------------')
            disp('Data Information');
            disp('----------------')
            disp([  'Field strength (T)                     : ' num2str(this.B0)]);
            fprintf('Echo time, TE (ms)                     : [%s] \n',num2str((this.te*1e3).',' %.2f'));
            fprintf('Repetition time, TR (ms)               : %s \n',num2str((this.tr*1e3).',' %.2f'));
            fprintf('Flip angles (degree)                   : [%s] \n',num2str((this.fa).',' %.2f'));
            
            disp('----------------------')
            disp('Parameters to be fixed')
            disp('----------------------')
            disp(['Relative myelin water density            : ' num2str(this.rho_mw)]);
            disp(['Myelin isotropic susceptibility (ppm)    : ' num2str(this.x_i)]);
            disp(['Myelin anisotropic susceptibility (ppm)  : ' num2str(this.x_a)]);
            disp(['Exchange term (ppm)                      : ' num2str(this.E)]);
            disp(['Myelin T1 (ms)                           : ' num2str(this.t1_mw*1e3)]);

            fprintf('\n')

        end

        %% higher-level data fitting functions
        % Wrapper function of fit to handle image data; automatically segment data and fitting in case the data cannot fit in the GPU in one go
        function  [out] = estimate(this, data, mask, extraData, fitting)
        % Perform MCR-MWI model parameter estimation based on askAdam
        % Input data are expected in multi-dimensional image
        % 
        % Input
        % -----------
        % data      : 5D variable flip angle, multiecho GRE, [x,y,z,te,fa]
        % mask      : 3D signal mask, [x,y,z]
        % extradata : Optional additional data
        %   .freqBKG: 3D/4D initial estimation of total field [Hz] (highly recommended)
        %   .pini   : 3D initial estimation of B1 offset [rad]  (highly recommended)
        %   .ff     : 3D/4D fibre fraction map, [x,y,z,nF] (for GRE-DIMWI, or fitting.HCFMprior.isFibreOrientation = true)
        %   .theta  : 3D/4D angle between B0 and fibre orientation, [x,y,z, nF] (for GRE-DIMWI, or fitting.HCFMprior.isFibreOrientation = true)
        %   .IWF    : 3D volume fractino IC/(IC+EC), [x,y,z] (for GRE-DIMWI only)
        %   .priorLabels : 3D label map, [x,y,z] (fitting.GaussianPrior.mode = 'data': one centre per label)
        %   .GaussianPriorMu<param>, .GaussianPriorSD<param> : 3D centre/width maps (fitting.GaussianPrior.mode = 'user')
        % fitting   : fitting algorithm parameters (see fit function)
        % 
        % Output
        % -----------
        % out       : output structure contains all estimation results
        % 
            
            % display basic info
            this.display_data_model_info;

            % get all fitting algorithm parameters 
            fitting = this.check_set_default(fitting,data);
            [extraData, voxelMaps] = mcmc_bayes.take_voxel_maps(extraData);    % extraData.noiseSigma/.priorLabels (mcmc_bayes per-voxel inputs), not seen by FWD

            % normalised data if needed
            [data, mask, extraData, scaleFactor] = this.prepare_data(data, mask, extraData, fitting);

            % convert datatype to single
            data        = single(data);
            mask        = mask > 0;
            extraData   = utils.struct2single(extraData);

            % opt-in Gaussian prior (askadam): 'data' mode uses extraData.priorLabels for per-label centres
            isGP = fitting.GaussianPrior.lambda > 0;
            gpLabels = [];
            if isGP && strcmp(fitting.GaussianPrior.mode,'data') && ~isempty(voxelMaps.priorLabels)
                gpLabels = voxelMaps.priorLabels; voxelMaps.priorLabels = [];
            end
            if isGP; [extraData, gpInfo] = this.gaussian_prior_user_maps(extraData, mask, fitting); end

            %%%%%%%%%%%%%%%% Step 2: Memory management %%%%%%%%%%%%%%%%

            % --- [Experimental] estimate memory usage using a small batch of data size ---
            % this method tends to be more conservative than the actual memory ussage
            fitting = mcmc_bayes.voxel_maps_to_fitting(fitting, voxelMaps, mask, scaleFactor);   % -> fitting.ricianSigma (fitted-data units), fitting.prior.hierarchical.labels
            fittingSeg = fitting;
            if isGP && strcmp(fitting.GaussianPrior.mode,'data'); fittingSeg.GaussianPrior.lambda = 0; end   % no prior maps yet
            [seg,NSegment] = utils.find_optimal_segment_3D(this, data, mask, fittingSeg, extraData);
            % priors coupling voxels (free hierarchical, MRF) need the whole volume in one call
            if strcmpi(fitting.solver,'mcmc') && strcmpi(fitting.mcmcClass,'mcmc_bayes') && NSegment > 1 && mcmc_bayes.needs_single_segment(fitting)
                error('gpuMCRMWI:singleSegment', ...
                    ['The mcmc_bayes prior couples voxels (free hierarchical or MRF) and needs the whole volume in one ' ...
                     'GPU call, but the data were divided into %d segments. Reduce the volume or use fixed hyperparameters.'], NSegment);
            end

            % parameter estimation
            if isGP && strcmp(fitting.GaussianPrior.mode,'data')
                % two-step: (1) fit without the Gaussian prior; (2) centres/widths from it; (3) fit with the prior
                disp('Gaussian prior (data-driven): pass 1, fit without the prior');
                out1 = this.run_segments(data, mask, extraData, fittingSeg, seg, NSegment);
                [extraData, gpInfo] = this.gaussian_prior_data_maps(extraData, mask, fitting, out1.final, gpLabels);
                disp('Gaussian prior (data-driven): pass 2, fit with the prior');
            end
            out = this.run_segments(data, mask, extraData, fitting, seg, NSegment);
            out.mask = mask;
            if isGP
                out.GaussianPrior = gpInfo;
                if strcmp(fitting.GaussianPrior.mode,'data')
                    out1.final.S0 = out1.final.S0 * scaleFactor;  out1.min.S0 = out1.min.S0 * scaleFactor;
                    out.firstPass = struct('final', out1.final, 'min', out1.min);
                end
            end
            %%%%%%%%%%%%%%%% End Step 2 %%%%%%%%%%%%%%%%
            
            % save the estimation results if the output filename is provided
            % askadam.save_askadam_output(fitting.outputFilename,out)
            switch fitting.solver
                case 'askadam'

                    out.min.S0      = out.min.S0 * scaleFactor; % undo scaling
                    out.final.S0    = out.final.S0 * scaleFactor; % undo scaling

                    askadam.save_askadam_output(fitting.outputFilename,out)
                case 'mcmc'

                    % rescale M0
                    for k = 1:numel(fitting.metric)
                        out.(fitting.metric{k}).S0 = out.(fitting.metric{k}).S0 *scaleFactor;
                    end
                    out.posterior.S0 = out.posterior.S0 *scaleFactor;
                    mcmc.save_mcmc_output(fitting.outputFilename,out)
            end


            % save the estimation results if the output filename is provided
            askadam.save_askadam_output(fitting.outputFilename,out)

        end

        % Data fitting function, can be 2D (voxel) or 4D (image-based)
        function [out] = fit(this,data,mask,fitting,extraData)
        %
        % Input
        % -----------
        % dwi       : S0 normalised 4D dwi images, [x,y,slice,diffusion], 4th dimension corresponding to [Sl0_b1,Sl0_b2,Sl2_b1,Sl2_b2, etc.]; the order of bval must match the order in the constructor gpuNEXI
        % mask      : 3D signal mask, [x,y,slice]
        % fitting   : fitting algorithm parameters
        %   .Nepoch             : no. of maximum iterations, default = 4000
        %   .initialLearnRate   : initial gradient step size, default = 3e-3 (askadam)
        %   .decayRate          : decay rate of gradient step size; learningRate = initialLearnRate / (1+decayRate*epoch), default = 5e-4 (askadam)
        %   .convergenceValue   : convergence tolerance, based on the slope of last 'convergenceWindow' data points on loss, default = 1e-8
        %   .convergenceWindow  : number of data points to check convergence, default = 20
        %   .tol                : stop criteria on metric value, default = 1e-3
        %   .lambda             : regularisation parameter, default = 0 (no regularisation)
        %   .TVmode             : mode for TV regulariation, '2D'|'3D', default = '2D'
        %   .regmap             : parameter map used for regularisation, 'fa'|'ra'|'Da'|'De', default = 'fa'
        %   .lossFunction       : loss for data fidelity term, 'L1'|'L2'|'MSE', default = 'L1'
        %   .display            : online display the fitting process on figure, true|false, defualt = false
        %   .isWeighted         : is cost function weighted, true|false, default = true
        %   .weightMethod       : Weighting method, '1stecho'|'norm', default = '1stecho'
        %   .weightPower        : power order of the weight, default = 2
        %   .DIMWI.isFitIWF     : Vic is a free parameter, default = true
        %   .DIMWI.isFitFreqMW  : MW frequency is a free parameter, default = true
        %   .DIMWI.isFitFreqIW  : IW frequency is a free parameter, default = true
        %   .DIMWI.isFitR2sEW   : EW R2* is a free parameter, default = true
        %   .isFitExchange      : exchange is a free parameter, default = true
        %   .isEPG              : use EPG-X signal instead of BM analytical solution, default = true
        %   .HCFMprior          : (askadam only, opt-in) Gaussian prior of freqMW and freqIW centred on the hollow-cylinder
        %                         fibre model (HCFM) prediction at the current g-ratio
        %       .lambda             : weight, default = 0 (off)
        %       .isFibreOrientation : false = orientation-averaged (no extra input, default);
        %                             true = fibre angles/fractions from extraData.theta (or .fo) and .ff
        %       .dchi_i, .dchi_a    : uncertainty of the isotropic/anisotropic myelin susceptibility (ppm), default = 0.03
        %       .dE                 : uncertainty of the exchange term E (ppm), default = 0.015
        %       .sigmaMin           : floor of the prior width (Hz), default = 0.5
        %   .R2sEWgeIW          : (askadam only, opt-in) one-sided penalty enforcing R2*EW >= R2*IW
        %       .lambda             : weight, default = 0 (off)
        %   .GaussianPrior      : (askadam only, opt-in) Gaussian prior lambda * sum_p mean_v ((theta_p - mu_p)/sd_p)^2
        %       .lambda             : weight, default = 0 (off)
        %       .params             : penalised parameters, default = {'R2sMW','kIEWM'}
        %       .mode               : 'data' (default): estimate() fits without the prior first; centre = median,
        %                             width = 1.4826 x MAD of that fit (per label of extraData.priorLabels, if given);
        %                             'user': centres/widths from .mu.<param>/.sd.<param> (defaults R2sMW 100/17 1/s,
        %                             kIEWM 2/1 1/s) or maps extraData.GaussianPriorMu<param>/GaussianPriorSD<param>
        %       .minVoxels          : 'data' mode: labels with fewer voxels use the global centre, default = 100
        %
        % Output
        % -----------
        % out       : output structure
        %   .final      : final results (see properties for other parameters)
        %       .loss       : final loss metric
        %   .min        : results with the minimum loss metric across all iterations
        %       .loss       : loss metric      
        %
        % Description: askAdam Image-based NEXI model fitting
        %
        % Kwok-Shing Chan @ MGH
        % kchan2@mgh.harvard.edu
        % Date created: 19 July 2024
        % Date modified:
        %
        %
            
            % get image size
            dims = size(data,1:3);

            %%%%%%%%%%%%%%%%%%%% 1. Validate and parse input %%%%%%%%%%%%%%%%%%%%
            if nargin < 3 || isempty(mask); mask = ones(dims,'logical'); end % if no mask input then fit everthing
            if nargin < 4; fitting = struct(); end

            % get all fitting algorithm parameters 
            fitting                 = this.check_set_default(fitting,data);
            % determine fitting parameters
            this                    = this.updateProperty(fitting);
            fitting.modelParams     = this.modelParams;
            % set fitting boundary if no input from user
            if isempty( fitting.ub); fitting.ub = this.ub(1:numel(this.modelParams)); end
            if isempty( fitting.lb); fitting.lb = this.lb(1:numel(this.modelParams)); end

            % opt-in priors: fibre inputs of the HCFM prior are not forward-model inputs
            [extraData, priorFO, gpMaps] = gpuMCRMWI.take_prior_inputs(extraData);

            % set initial starting points
            pars0                   = this.determine_x0(data,fitting,mask,extraData);
            % pars0 = this.estimate_prior(data,mask,extraData);

            % load pre-trained ANN
            ann_epgx_phase          = load(fitting.epgx_phase_ann,'dlnet');  ann_epgx_phase.dlnet.alpha  = 0.01;
            ann_epgx_magn           = load(fitting.epgx_mag_ann,'dlnet');    ann_epgx_magn.dlnet.alpha   = 0.01;

            % gacelle does not check your extra data, so put them onto gpu now
            extraData               = utils.struct2gpusingle(extraData);
            
            %%%%%%%%%%%%%%%%%%%% End 1 %%%%%%%%%%%%%%%%%%%%

            %%%%%%%%%%%%%%%%%%%% 2. Setting up all necessary data, run askadam and get all output %%%%%%%%%%%%%%%%%%%%
            % 2.1 setup fitting weights
            w = this.compute_optimisation_weights(data,fitting); % This is a customised funtion

            % split data into real and imaginary parts for complex-valued data
            if fitting.isComplex; data = cat(6,real(data),imag(data)); end

            % 2.2 display optimisation algorithm parameters
            this.display_algorithm_info(fitting)

            % askadam.optimisation does not see extractData so we have to manually mask the data inside here, make sure the voxel is on the second dimension
            % extraData   = structfun(@transpose, utils.gpu_vectorise_NDto2D_struct(extraData,mask) ,'UniformOutput',false);
            extraData   = utils.masking_ND2GD_preserve_struct(extraData,mask) ;

            % 2.3 askAdam optimisation main
            switch fitting.solver
                case 'askadam'

                    if fitting.HCFMprior.lambda > 0 || fitting.R2sEWgeIW.lambda > 0 || fitting.GaussianPrior.lambda > 0
                        % opt-in priors: custom regulariser (TV, if fitting.lambda > 0, + HCFM prior + order penalty + Gaussian prior)
                        regInput    = this.setup_prior_input(fitting, mask, extraData, priorFO, gpMaps);
                        out         = askadam().optimisation(data, mask, w, pars0, fitting, {@this.FWD, @gpuMCRMWI.prior_regulariser}, ...
                                                             {{fitting, extraData, ann_epgx_phase.dlnet, ann_epgx_magn.dlnet}, regInput});
                    else
                        out         = askadam().optimisation(data, mask, w, pars0, fitting, @this.FWD, fitting, extraData,ann_epgx_phase.dlnet,ann_epgx_magn.dlnet);
                    end

                    if fitting.isComplex
                        out.final.dfreqBKG  = permute(out.final.dfreqBKG,[1 2 3 5 4]);
                        out.min.dfreqBKG    = permute(out.min.dfreqBKG,[1 2 3 5 4]);
                    end

                case 'mcmc'
                    fitting.xStepSize = this.step;

                    % 3.1. initial global optimisation
                    out         = feval(fitting.mcmcClass).optimisation(data, mask, w, pars0, fitting, @this.FWD, fitting, extraData,ann_epgx_phase.dlnet,ann_epgx_magn.dlnet);

                    % metric maps of the per-flip-angle dfreqBKG1..N as one dfreqBKG [x,y,z,Nfa] (as askadam);
                    % out.posterior and out.diagnostics keep the per-flip-angle names
                    if fitting.isComplex && isfield(fitting,'metric')
                        for km = 1:numel(fitting.metric)
                            m = fitting.metric{km};
                            if isfield(out,m) && isfield(out.(m),'dfreqBKG1')
                                Nfa = numel(this.fa); c = cell(1,Nfa);
                                for kfa = 1:Nfa; c{kfa} = out.(m).(sprintf('dfreqBKG%d',kfa)); end
                                out.(m).dfreqBKG = cat(4, c{:});
                                out.(m) = rmfield(out.(m), arrayfun(@(k) sprintf('dfreqBKG%d',k), 1:Nfa, 'UniformOutput', false));
                            end
                        end
                    end

                    % if fitting.isComplex
                    %     out.final.dfreqBKG  = permute(out.final.dfreqBKG,[1 2 3 5 4]);
                    %     out.min.dfreqBKG    = permute(out.min.dfreqBKG,[1 2 3 5 4]);
                    % end
                    
            end
            
            disp('The process is completed.')
            disp('##############################################')
            
            % clear GPU
            reset(gpuDevice)
            
        end

        % compute weights for optimisation
        function w = compute_optimisation_weights(this,data,fitting)
        % 
        % Output
        % ------
        % w         : ND signal masked wegiths
        %
            if fitting.isWeighted
                switch lower(fitting.weightMethod)
                    case 'norm'
                       % weights using echo intensity, as suggested in Nam's paper
                        w = sqrt(abs(data));
                    case '1stecho'
                        p = fitting.weightPower;
                        % weights using the 1st echo intensity of each flip angle
                        w = bsxfun(@rdivide,abs(data).^p,abs(data(:,:,:,1,:)).^p);
                end
            else
                w = ones(size(data));
            end

            w(w>1) = 1; w(w<0) = 0;

            % separate real/imaginary parts into 6th dim
            if fitting.isComplex
                w = repmat(w,1,1,1,1,1,2);
            end
        end

        %% Prior estimation related functions

        % determine how the starting points will be set up
        function x0 = determine_x0(this,y,fitting,mask,extraData) 

            disp('---------------');
            disp('Starting points');
            disp('---------------');

            dims = size(y,1:3);

            if ischar(fitting.start)
                switch lower(fitting.start)
                    case 'prior'
                        % using maximum likelihood method to estimate starting points
                        x0 = this.estimate_prior(y,mask,extraData);
    
                    case 'default'
                        % use fixed points
                        fprintf('Using default starting points for all voxels at [%s]: [%s]\n', cell2str(this.modelParams),replace(num2str(this.startPoint(:).',' %.2f'),' ',','));
                        x0 = utils.initialise_x0(dims,this.modelParams,this.startPoint);

                        % size of dfreqBKG depends on number of flip angles
                        if isfield(x0,'dfreqBKG'); x0.dfreqBKG = repmat(x0.dfreqBKG,[1,1,1,1,size(extraData.freqBKG,5)]); end

                end
            else
                % user defined starting point
                x0 = fitting.start(:);
                fprintf('Using user-defined starting points for all voxels at [%s]: [%s]\n',cell2str(this.modelParams),replace(num2str(x0(:).',' %.2f'),' ',','));
                x0 = utils.initialise_x0(dims,this.modelParams,x0);

                % size of dfreqBKG depends on number of flip angles
                if isfield(x0,'dfreqBKG'); x0.dfreqBKG = repmat(x0.dfreqBKG,[1,1,1,1,size(extraData.freqBKG,5)]); end
            end
            
            % make sure the input is bounded
            x0 = askadam.set_boundary(x0,fitting.ub,fitting.lb);

            fprintf('Estimation lower bound [%s]: [%s]\n',      cell2str(this.modelParams),replace(num2str(fitting.lb(:).',' %.2f'),' ',','));
            fprintf('Estimation upper bound [%s]: [%s]\n',      cell2str(this.modelParams),replace(num2str(fitting.ub(:).',' %.2f'),'  ',','));
            ('---------------');
        end

        % estimate starting points
        function pars0 = estimate_prior(this,data,mask,extraData)
        % Estimation starting points 

            dims = size(data,1:3);

            % initiate starting point of all parameters
            pars0 = utils.initialise_x0(dims,this.modelParams,this.startPoint);
            
            disp('Estimate starting points based on hybrid fixed points/prior information ...')
            
            % update S0
            S0 = zeros([dims numel(this.fa)]);
            for kfa = 1:numel(this.fa)
                [~,S0(:,:,:,kfa)]  = this.R2star_trapezoidal(abs(data(:,:,:,:,kfa)),this.te);
            end
            S0(isnan(S0)) = 0; S0(isinf(S0)) = 0;
            despot1_obj = despot1(this.tr,this.fa);
            [t1, M0, ~] = despot1_obj.estimate(S0, mask, extraData.b1);
            pars0.(this.modelParams{1}) = single(M0);

            % update R1
            idx = find(ismember(this.modelParams,'R1IEW'));
            pars0.R1IEW = single(1./t1); pars0.R1IEW(isnan(pars0.R1IEW)) = 0; pars0.R1IEW(isinf(pars0.R1IEW)) = 0;
            pars0.R1IEW = max(pars0.R1IEW, this.lb(idx)); pars0.R1IEW = min(pars0.R1IEW, this.ub(idx));

            % update freqBKG
            if isfield(pars0,'dfreqBKG')
                pars0.dfreqBKG = repmat(pars0.dfreqBKG,[1,1,1,1,size(extraData.freqBKG,5)]);
            end

            [R2s,~]  = this.R2star_trapezoidal(mean(abs(data),5),this.te);
            % update R2*IW
            idx = find(ismember(this.modelParams,'R2sIW'));
            R2sIW = R2s - 3;
            R2sIW(isnan(R2sIW)) = single(this.startPoint(idx)); R2sIW(isinf(R2sIW)) = single(this.startPoint(idx)); 
            R2sIW = single(max(min(R2sIW,this.ub(idx)-2),this.lb(idx)+2));  % avoid boundaries
            pars0.R2sIW = R2sIW;

            % update R2*EW
            idx = find(ismember(this.modelParams,'R2sEW'));
            if ~isempty(idx)
                R2sEW = R2s + 3;
                R2sEW(isnan(R2sEW)) = single(this.startPoint(idx)); R2sEW(isinf(R2sEW)) = single(this.startPoint(idx)); 
                R2sEW = single(max(min(R2sEW,this.ub(idx)-2),this.lb(idx)+2));  % avoid boundaries
                pars0.R2sEW = R2sEW;
            end

        end
        
        %% Signal related functions

        % compute the forward model
        function [s] = FWD(this, pars, fitting, extraData, dlnet_phase,dlnet_magn)

            % MCMC: reassemble the per-flip-angle background-frequency offsets dfreqBKG1..N (see updateProperty)
            if ~isfield(pars,'dfreqBKG') && isfield(pars,'dfreqBKG1')
                c = cell(1,numel(this.fa));
                for kfa = 1:numel(this.fa); c{kfa} = pars.(sprintf('dfreqBKG%d',kfa)); end
                pars.dfreqBKG = cat(5, c{:});
            end

            TE =  permute(this.te, [2 3 4 1] );              % TE always on 4th dim
            FA =  permute(deg2rad(this.fa), [2 3 4 5 1] );   % FA always on 5th dim

            Nfa = numel(this.fa);

            S0      = pars.S0;
            mwf     = pars.MWF;
            if fitting.DIMWI.isFitIWF; iwf  = pars.IWF; else; iwf = extraData.IWF; end
            r2sMW   = pars.R2sMW;
            r2sIW   = pars.R2sIW;
            r1iew   = pars.R1IEW;

            if fitting.isFitExchange;       kiewm = pars.kIEWM; end

            % external effects
            if ~fitting.isComplex % magnitude fitting
                freqBKG = 0;                          
                pini    = 0;
            else    % other fittings
                freqBKG = pars.dfreqBKG + extraData.freqBKG;
                pini    = pars.dpini    + extraData.pini;
                
            end
        
            % Forward model
            %%%%%%%%%%%%%%%%%%%% DIMWI related operations %%%%%%%%%%%%%%%%%%%%
            % Compartmental Signals
            S0MW        = S0 .* mwf;
            S0IW        = S0 .* (1-mwf) .* iwf;
            S0EW        = S0 .* (1-mwf) .* (1-iwf);
            totalVolume = S0IW + S0EW + S0MW/this.rho_mw; totalVolume = max(totalVolume,askadam.epsilon); % avoid division by zeros
            MVF         = (S0MW/this.rho_mw) ./ totalVolume; MVF = max(MVF,askadam.epsilon); % avoid division by zeros in BM calculation

            if ~fitting.DIMWI.isFitFreqMW || ~fitting.DIMWI.isFitFreqIW || ~fitting.DIMWI.isFitR2sEW
                hcfm_obj = HCFM(this.te,this.B0);

                % derive g-ratio
                if isfield(fitting,'solver') && strcmpi(fitting.solver, 'mcmc')
                    g = arrayfun(@hcfm_gratio,abs(S0IW)./totalVolume,MVF);
                else
                    g = hcfm_gratio(abs(S0IW)./totalVolume,MVF);
                end
                g = max(g, this.epsilon);

            end
            
           % extra decay on extracellular water estimated by HCFM 
           if ~fitting.DIMWI.isFitR2sEW
                
                % assume extracellular water has the same T2* as intra-axonal water
                r2sEW   = r2sIW;
                % fibre volume fraction
                % fibre volume fraction
                if isfield(fitting,'solver') && strcmpi(fitting.solver, 'mcmc')
                    fvf = arrayfun(@hcfm_fibre_volume_fraction,abs(S0IW)./totalVolume,abs(S0EW)./totalVolume,MVF);
                else
                    fvf = hcfm_fibre_volume_fraction(abs(S0IW)./totalVolume,abs(S0EW)./totalVolume,MVF);
                end
                fvf = max(fvf,askadam.epsilon);

                % signal dephase in extracellular water due to myelin sheath, Eq.[A7]
                decayEW = hcfm_obj.DephasingExtraaxonal(fvf,g,this.x_i,this.x_a,extraData.theta);
                decayEW = permute(decayEW,[4 2 3 1 5 6]);

           else
                r2sEW  = pars.R2sEW;
                decayEW = 0;
           end

           % determine the source of compartmental frequency shifts
           % compute frequency shifts given theta
            if ~fitting.DIMWI.isFitFreqMW 

                % in ppm
                freqMW = hcfm_obj.FrequencyMyelin(this.x_i,this.x_a,g,extraData.theta,this.E) / (this.B0*this.gyro);
            else

                freqMW  = pars.freqMW;
            end

            if ~fitting.DIMWI.isFitFreqIW 

                % in ppm
                freqIW = hcfm_obj.FrequencyAxon(this.x_a,g,extraData.theta) / (this.B0*this.gyro);

            else

                freqIW  = pars.freqIW;

            end

            freqEW = this.freq_EW;

            %%%%%%%%%%%%%%%%%%%% T1 model %%%%%%%%%%%%%%%%%%%%
            
            if fitting.isFitExchange
                if fitting.isEPG
                    % EPG-X
                    features = feature_preprocess_MCRMWI_MLP_EPGX_leakyrelu( repmat(MVF(:),Nfa,1),      1./repmat(r1iew(:),Nfa,1), ...
                                                                             repmat(kiewm(:),Nfa,1),    (squeeze(FA) .* extraData.b1(:).').', ...    % true_famp = (FA .* extraData.b1(:).').';
                                                                             this.tr, 1./repmat(r2sIW(:),Nfa,1), this.t1_mw);
                    features    = dlarray(features,'CB');
                    
                    % phase of long T2 components
                    S0IEW_phase   = mlp_model_leakyRelu(dlnet_phase.parameters,features,dlnet_phase.alpha);
                    S0IEW_phase   = reshape(S0IEW_phase,[size(MVF),1,1,Nfa]);
    
                    % get magnitude signal difference from BM
                    Ss_diff    = mlp_model_leakyRelu(dlnet_magn.parameters,features,dlnet_magn.alpha);
                    Ss_diff    = shiftdim( reshape(Ss_diff,[2, size(MVF),1,1,Nfa]), 1);
    
                    [S0MW, S0IEW]   = (this.model_BM_2T1_analytical(this.tr, FA .* extraData.b1, MVF,r1iew,1./this.t1_mw,kiewm));   % S0MW here is indeed S0Myelin, recycle variable to reduce memory, S0MW and S0IEW here are saturation fractors
                    S0MW            = (S0MW  + Ss_diff(:,:,:,:,:,2)) .* totalVolume .* this.rho_mw;   S0MW  = max(S0MW, this.epsilon);    % 20250819: fix bug with wrong order
                    S0IEW           = (S0IEW + Ss_diff(:,:,:,:,:,1)) .* totalVolume;                  S0IEW = max(S0IEW, this.epsilon);   % 20250819: fix bug with wrong order
                
                else
                    % BM analytical solution
                    [S0MW, S0IEW]   = (this.model_BM_2T1_analytical(this.tr, FA .* extraData.b1, MVF,r1iew,1./this.t1_mw,kiewm));   % S0MW here is indeed S0Myelin, recycle variable to reduce memory
                    S0MW            = S0MW  .* totalVolume .* this.rho_mw;
                    S0IEW           = S0IEW .* totalVolume;
                    S0IEW_phase     = 0;
                end
            else
                % FA is already on dim 5 (as in the exchange branch); shiftdim moved it to another dimension, which broke the
                % output size with per-flip-angle inputs (e.g. extraData.pini [x,y,z,1,Nfa]) on complex data
                [S0MW, S0IEW] = this.model_Bloch_2T1(this.tr,S0MW,S0IW+S0EW,this.t1_mw,1./r1iew,FA .* extraData.b1);
                S0IEW_phase   = 0;
            end

            %%%%%%%%%%%%%%%%%%%% Forward model %%%%%%%%%%%%%%%%%%%%
                % direct call for both solvers (implicit expansion): arrayfun fails on the mixed-shape inputs of the MCMC
                % path (per-FA terms on dim 5, TE on dim 4, EPG-X output as dlarray)
                [Sreal,Simag] = compute_gremwi_signal(S0MW,S0IEW.*iwf,S0IEW.*(1-iwf),r2sMW,r2sIW,r2sEW,freqMW,freqIW,freqEW,freqBKG,pini,decayEW,extraData.ff,TE,this.B0,this.gyro,S0IEW_phase);
                % weighted sum all fibre for DIMWI
                Sreal = sum(Sreal,6);
                Simag = sum(Simag,6);

                if fitting.isComplex
                    s = cat(6,Sreal,Simag);
                else
                    s = sqrt(Sreal.^2 + Simag.^2);
                end

                % vectorise to match maksed measurement data
                s = utils.reshape_ND2GD(s,[]);
                % the EPG-X networks return dlarray; the MCMC likelihood needs a plain (gpu)Array
                if isfield(fitting,'solver') && strcmpi(fitting.solver, 'mcmc') && isa(s,'dlarray'); s = extractdata(s); end
            
        end
        
        function [m0,mwf] = superfast_mwi_2m_mcr(this,img,t2s,mask,b1map, isSuperfast)
        % [m0,mwf,t2s_iew,t1_iew] = superfast_mwi_2m_mcr_self(img,te,fa,tr,t2s,t1_mw,mask,b1map,mode)
        %
        % Input
        % --------------
        % img           : variable flip angle multi-echo GRE image, 5D [row,col,slice,TE,Flip angle]
        % te            : echo times in second
        % fa            : flip angle in degree
        % tr            : repetition time in second
        % t2s           : T2* of the two pools, in second, [T2sMW,T2sIEW], if empty
        %                 then default values for 3T will be used
        % t1_mw         : T1 of MW, in second, if empty
        %                 then a default value for 3T will be used
        % mask          : signal mask, (optional)
        % b1map         : B1 flip angel ratio map, (optional)
        % mode          : IEW T1 estimation approach, ('superfast' or 'normal')
        %
        % Output
        % --------------
        % m0            : proton density of each pool, 4D [row,col,slice,pool]
        % mwf           : myelin water fraction map, range [0,1]
        %
        % Description:  Direct matrix inversion based on simple 2-pool model, i.e.
        %               S(te,fa) = E1 * M0 * E2s
        %               Useful to estimate initial starting points for MWI fitting
        %
        % Kwok-shing Chan @ DCCN
        % k.chan@donders.ru.nl
        % Date created: 12 Nov 2020
        % Date modified:
        %
        %
        % get size in all image dimensions
        dims = size(img,1:3);
        
        % check input
        if isempty(t2s)
            t2s = [10e-3, 60e-3];   % 3T, [MW, IEW], in second
        end
        if nargin < 5 || isempty(b1map)
            b1map = ones(dims);
        end
        if nargin < 4 || isempty(mask)
            mask = ones(dims);
        end

        % % IEW T1 estimation is relative insensitive to the change of its T2*
        despot1_obj         = despot1(this.tr,this.fa);
        % [t1_iew, ~, ~]      = despot1_obj.estimate(permute(abs(img(:,:,:,1,:)),[1 2 3 5 4]), mask, b1map);
        % t1_iew(t1_iew>5)    = 5;
        % mask_nonCSF         = and(t1_iew>0.1,t1_iew<5);
        % thres               = median(t1_iew(mask_nonCSF),"omitmissing") + iqr(t1_iew(mask_nonCSF));
        % t1_iew(t1_iew<thres) = thres;
        
        % assign T2* to IEW
        ind     = find(this.te>1.5*t2s(1));
        if isempty(ind)
            t2s_iew = zeros([dims length(this.fa)]);
            for kk = 1:length(this.fa)
                [~,~,t2s_iew(:,:,:,kk)] = this.R2star_trapezoidal(abs(img(:,:,:,:,kk)),this.te);
            end
        else
            t2s_iew = zeros([dims length(this.te)-length(ind) length(this.fa)]);
            for kk = 1:length(this.fa)
                for k = 1:length(this.te)-length(ind)
                    [~,~,t2s_iew(:,:,:,k,kk)] = this.R2star_trapezoidal(abs(img(:,:,:,k:end,kk)),this.te);
                end
            end
        end
        t2s_iew = reshape(t2s_iew,[dims size(t2s_iew,4)*size(t2s_iew,5)]);
        t2s_iew = median(t2s_iew,4); % t2s_iew = max(t2s_iew,[],4);

        t2s(2)  = median(t2s_iew(t2s_iew<200e-3),"omitmissing") + iqr(t2s_iew(t2s_iew<200e-3));

        if isSuperfast
            % T2* decay matrix
            E2s1    = exp(-this.te(:)/t2s(1));
            E2s2	= exp(-this.te(:)/t2s(2));
            E2s     = [E2s1,E2s2];
    
            s0_iew  = zeros([dims length(this.fa)]);
            for kfa = 1:length(this.fa)
    
                tmp = reshape(abs(img(:,:,:,:,kfa)),prod(dims),length(this.te));
    
                s0 = E2s \ tmp.';
    
                s0_iew(:,:,:,kfa)   = reshape(s0(2,:),dims);
            end
            
        else
            % get IEW signal amplitude for DESPOT1, which should be more robust
            % s0_mw   = zeros([dims length(fa)]);
            s0_iew  = zeros([dims length(this.fa)]);
            for kfa = 1:length(this.fa)
    
            tmp = reshape(abs(img(:,:,:,:,kfa)),prod(dims),length(this.te));
    
            s0 = zeros(2,prod(dims));
            for k = 1:prod(dims)
                if mask(k) ~= 0
                    % T2* decay matrix
                    E2s = [exp(-this.te(:)/t2s(1)),exp(-this.te(:)/t2s_iew(k))];
        
                    s0(:,k) = E2s \ tmp(k,:).';
                end
            end
            % s0_mw(:,:,:,kfa)    = reshape(s0(1,:),dims);
            s0_iew(:,:,:,kfa)   = reshape(s0(2,:),dims);
            end
        end
        % IEW T1 estimation is relative insensitive to the change of its T2*
        [t1_iew, ~, ~] = despot1_obj.estimate(s0_iew, mask, b1map);
        
        % main
        tmp     = reshape(abs(img),prod(dims),length(this.te),length(this.fa));
        m0      = zeros([prod(dims),2]);
        for k = 1:prod(dims)
            if mask(k) ~= 0
            
                % T1-T2* signal
                temp = squeeze(tmp(k,:,:)).';
        
                % T2* decay matrix
                if isSuperfast
                    E2s = [exp(-this.te(:).'/t2s(1));exp(-this.te(:).'/t2s(2))];
                else
                    E2s = [exp(-this.te(:).'/t2s(1));exp(-this.te(:).'/t2s_iew(k))];
                end
                
                % T1 steady-state matrix
                E1_mw  = sind(this.fa(:)*b1map(k)) .* (1-exp(-this.tr/this.t1_mw))./(1-cosd(this.fa(:)*b1map(k))*exp(-this.tr/this.t1_mw));
                E1_iew = sind(this.fa(:)*b1map(k)) .* (1-exp(-this.tr/t1_iew(k)))./(1-cosd(this.fa(:)*b1map(k))*exp(-this.tr/t1_iew(k)));
                E1 = [E1_mw,E1_iew];
                
                % matrix inversion
        %         temp2 = pinv(E1)*temp*pinv(E2s);
                temp2 = (E1 \ temp) / (E2s);
                
                % the diagonal components represent signal amplitude
                m0(k,:) =  diag(temp2);
            end
        end
        
        
        m0 = reshape(m0,[dims 2]);
        
        % compute MWF
        mwf = m0(:,:,:,1) ./ sum(m0,4);
        mwf(mwf<0)      = 0; mwf(isnan(mwf)) = 0; mwf(isinf(mwf)) = 0;
        m0(m0 < 0)      = 0; m0(isinf(m0))   = 0; m0(isnan(m0))   = 0;
        
        end

        %% Utilities

        % validate extra data
        function [extraData,mask] = validate_data(this,data,extraData,mask,fitting)

            dims = size(data,1:3);

            if ~fitting.DIMWI.isFitIWF && ~isfield(extraData,'IWF')
                error('Field IWF is missing in exraData structure variable for DIMWI model');
            end
            if ~isfield(extraData,'freqBKG')
                extraData.freqBKG = zeros(dims);
                if fitting.isComplex
                    warning('No total field map is provided for fitting complex-valued data.');
                end
            else
                if ndims(extraData.freqBKG) == 4
                    extraData.freqBKG = permute(extraData.freqBKG,[1 2 3 5 4]);
                end
            end
            if ~isfield(extraData,'pini')
                % extraData.pini = zeros(dims);
                extraData.pini = angle( data(:,:,:,1,1) ./ exp(1i* 2*pi*extraData.freqBKG * (this.B0*this.gyro) .* permute(this.te(1),[2 3 4 1])));
            end
            if ~isfield(extraData,'b1')
                extraData.b1 = ones(dims);
                warning('Missing B1+ map. Assuming B1=1 everywhere.');
            end

            fields = fieldnames(extraData); for kfield = 1:numel(fields); extraData.(fields{kfield}) = single( extraData.(fields{kfield})); end

            despot1_obj          = despot1(this.tr,this.fa);
            [t1, ~, mask_fitted] = despot1_obj.estimate(permute(abs(data(:,:,:,1,:)),[1 2 3 5 4]), mask, extraData.b1);
            [R2star,~]           = this.R2star_trapezoidal(mean(abs(data),5),this.te);

            % DIMWI, and/or the HCFM prior with measured fibre orientations (opt-in)
            isDIMWI   = ~fitting.DIMWI.isFitFreqMW || ~fitting.DIMWI.isFitFreqIW || ~fitting.DIMWI.isFitR2sEW;
            isPriorFO = isfield(fitting,'HCFMprior') && fitting.HCFMprior.lambda > 0 && fitting.HCFMprior.isFibreOrientation;
            if isDIMWI || isPriorFO
                % fibre fraction
                if isfield(extraData,'ff')
                    extraData.ff                        = bsxfun(@rdivide,extraData.ff,sum(extraData.ff,4));
                    mask                                = and(mask,min(~isnan(extraData.ff),[],4));
                    extraData.ff(isnan(extraData.ff))   = 0;
                    extraData.ff                        = permute(extraData.ff,[1 2 3 5 6 4]);
                else
                    error('Fibre fraction map (extraData.ff) is required for MCR-DIMWI and for fitting.HCFMprior.isFibreOrientation = true!');
                end
                % fibre orientation
                if ~isfield(extraData,'theta')
                    if ~isfield(extraData,'fo')
                        error('Fibre orientation map (extraData.theta or .fo) is required for MCR-DIMWI and for fitting.HCFMprior.isFibreOrientation = true!');
                    else
                        fo    = double(extraData.fo); % fibre orientation w.r.t. B0
                        theta = zeros(size(extraData.ff));
                        for kfo = 1:size(fo,5)
                            theta(:,:,:,:,:,kfo) = this.AngleBetweenV1MapAndB0(fo(:,:,:,:,kfo),this.B0dir);
                        end
                        extraData.theta = single(theta);
                        extraData = rmfield(extraData,"fo");
                    end
                else
                    extraData.theta = permute(extraData.theta,[1 2 3 5 6 4]);
                end
                extraData.theta = max(extraData.theta,askadam.epsilon);
                if isPriorFO
                    % kept apart from the forward-model inputs; removed from extraData in fit
                    extraData.hcfmPriorTheta = extraData.theta;
                    extraData.hcfmPriorFF    = extraData.ff;
                end
                if ~isDIMWI
                    % forward model as without DIMWI (one compartment set, no fibre sum)
                    extraData.theta = ones(dims,'single')*askadam.epsilon;
                    extraData.ff    = ones(dims,'single');
                end
            else
                extraData.theta = ones(dims,'single')*askadam.epsilon;
                extraData.ff    = ones(dims,'single');
            end
            if size(extraData.theta,6) ~= size(extraData.ff,6)
                error('The last dimention of the theta map does not match the last dimension of the fibre fraction map');
            end

            % final mask
            mask = and(mask,and(t1<=this.thres_T1,mask_fitted));
            mask = and(mask,R2star>=this.thres_R2star);
            mask = and(mask,min(abs(data(:,:,:,1,:))>0,[],5));


        end

        % normalise input data based on masked signal intensity at 98%
        function [data, mask, extraData, scaleFactor] = prepare_data(this,data, mask, extraData, fitting)

            mask = mask>0;
            
            % make sure input data are valid
            [extraData,mask] = this.validate_data(data,extraData,mask,fitting);

            despot1_obj          = despot1(this.tr,this.fa);
            [~, m0, mask_fitted] = despot1_obj.estimate(permute(abs(data(:,:,:,1,:)),[1 2 3 5 4]), mask, extraData.b1);

            scaleFactor = prctile( m0(mask_fitted>0), 98);

            data = data ./ scaleFactor;

            % mask sure no nan or inf
            [data,mask] = utils.remove_img_naninf(data,mask);

        end
        
        % inputs of the opt-in prior regulariser (askadam): TV settings, HCFM prior, R2*EW >= R2*IW penalty
        function regInput = setup_prior_input(this, fitting, mask, extraData, priorFO, gpMaps)

            % TV regularisation as askadam's default regulariser (applies only if fitting.lambda > 0)
            tvInput = {mask, fitting.lambda, fitting.regmap, fitting.TVmode, fitting.voxelSize};

            % HCFM frequency prior; constants in ppm, width floor converted from Hz to ppm
            p  = fitting.HCFMprior;
            hc = struct('lambda', p.lambda, 'x_i', this.x_i, 'x_a', this.x_a, 'E', this.E, 'rho', this.rho_mw, ...
                        'dchi_i', p.dchi_i, 'dchi_a', p.dchi_a, 'dE', p.dE, 'sigmaMin', p.sigmaMin / (this.B0*this.gyro), ...
                        'isFreqMW', fitting.DIMWI.isFitFreqMW, 'isFreqIW', fitting.DIMWI.isFitFreqIW);
            if hc.lambda > 0 && ~hc.isFreqMW && ~hc.isFreqIW
                warning('gpuMCRMWI:HCFMpriorUnused', 'fitting.HCFMprior is ignored: both freqMW and freqIW are fixed by DIMWI.');
                hc.lambda = 0;
            end
            if hc.lambda > 0
                % IWF given by extraData when it is not fitted (DIMWI.isFitIWF = false)
                if ~fitting.DIMWI.isFitIWF; hc.iwf = extraData.IWF(:); end
                if p.isFibreOrientation
                    if isempty(priorFO)
                        error('gpuMCRMWI:HCFMpriorFibre', ['fitting.HCFMprior.isFibreOrientation = true needs the fibre inputs prepared by ' ...
                              'estimate (extraData.theta or .fo, and .ff).']);
                    end
                    nF   = size(priorFO.theta,6);
                    th   = reshape(priorFO.theta, [], nF); th = th(mask(:) > 0, :);
                    wf   = reshape(priorFO.ff,    [], nF); wf = wf(mask(:) > 0, :);
                    wf   = wf ./ max(sum(wf,2), eps('single'));
                    hc.s2 = gpuArray(single(sin(double(th)).^2));    % [Nv, nF]
                    hc.w  = gpuArray(single(wf));                    % [Nv, nF]
                end
            end

            % R2*EW >= R2*IW order penalty
            ord = struct('lambda', fitting.R2sEWgeIW.lambda);
            if ord.lambda > 0 && ~fitting.DIMWI.isFitR2sEW
                warning('gpuMCRMWI:R2sEWgeIWUnused', 'fitting.R2sEWgeIW is ignored: R2sEW is not fitted (DIMWI.isFitR2sEW = false).');
                ord.lambda = 0;
            end

            % Gaussian prior: centre/width maps (from estimate) or, when fit is called directly, user scalars
            gp = struct('lambda', fitting.GaussianPrior.lambda, 'names', {{}}, 'mu', struct(), 'sd', struct());
            if gp.lambda > 0
                for k = 1:numel(fitting.GaussianPrior.params)
                    p = fitting.GaussianPrior.params{k};
                    if ~ismember(p, this.modelParams)
                        warning('gpuMCRMWI:GaussianPriorParam', 'fitting.GaussianPrior: %s is not a fitted parameter; ignored.', p); continue
                    end
                    if isfield(gpMaps, ['GaussianPriorMu' p])
                        mu = gpMaps.(['GaussianPriorMu' p]); sd = gpMaps.(['GaussianPriorSD' p]);
                    elseif strcmp(fitting.GaussianPrior.mode, 'user') && isfield(fitting.GaussianPrior.mu, p) && isfield(fitting.GaussianPrior.sd, p)
                        mu = fitting.GaussianPrior.mu.(p) * ones(size(mask), 'single'); sd = fitting.GaussianPrior.sd.(p) * ones(size(mask), 'single');
                    else
                        error('gpuMCRMWI:GaussianPriorInput', ['Gaussian prior of %s: no centre/width. The ''data'' mode runs through ' ...
                              'estimate(); the ''user'' mode needs fitting.GaussianPrior.mu/sd or extraData maps.'], p);
                    end
                    gp.names{end+1} = p;
                    gp.mu.(p) = gpuArray(single(utils.masking_ND2GD_preserve(mu, mask)));
                    gp.sd.(p) = gpuArray(single(utils.masking_ND2GD_preserve(sd, mask)));
                end
                if isempty(gp.names); gp.lambda = 0; end
            end

            regInput = {tvInput, hc, ord, gp};
        end

        % fit all memory segments and restore the full-volume output (the segment loop of estimate)
        function out = run_segments(this, data, mask, extraData, fitting, seg, NSegment)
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
                [dataSeg, maskSeg,extraDataSeg] = this.slice_segment(data, mask, fitRange, extraData);

                % run fitting
                [outSeg] = this.fit(dataSeg,maskSeg,mcmc_bayes.slice_voxel_maps(fitting, fitRange, size(mask,1:3)),extraDataSeg);

                % discard halo slices from this segment's output before restoring,
                % so segment boundaries never keep voxels from a neighbour's
                % independently-converged fit (no-op when seg(kseg).fit == .owned)
                outSeg = utils.crop_segment_output(outSeg, seg(kseg));

                % restore 'out' structure from segment
                out = utils.restore_segment_structure(out,outSeg,ownedRange,kseg);

            end
        end

        % Gaussian prior, 'user' mode: centre/width maps extraData.GaussianPriorMu<param>/SD<param> from user maps or
        % scalars (fitting.GaussianPrior.mu/sd). 'data' mode: user maps are not used (removed).
        function [extraData, info] = gaussian_prior_user_maps(this, extraData, mask, fitting)
            gp = fitting.GaussianPrior; info = struct('mode', gp.mode, 'params', {gp.params});
            if strcmp(gp.mode, 'data')
                f = fieldnames(extraData); f = f(startsWith(f, 'GaussianPrior'));
                if ~isempty(f)
                    warning('gpuMCRMWI:GaussianPriorUserMapsIgnored', 'fitting.GaussianPrior.mode = ''data'': extraData.%s ignored.', f{1});
                    extraData = rmfield(extraData, f);
                end
                return
            end
            dims = size(mask, 1:3);
            for k = 1:numel(gp.params)
                p = gp.params{k}; fm = ['GaussianPriorMu' p]; fs = ['GaussianPriorSD' p];
                if isfield(extraData, fm); mu = extraData.(fm); info.mu.(p) = 'map';
                elseif isfield(gp.mu, p);  mu = gp.mu.(p) * ones(dims); info.mu.(p) = gp.mu.(p);
                else; error('gpuMCRMWI:GaussianPriorInput', ['fitting.GaussianPrior.mode = ''user'': no centre for %s ' ...
                            '(set fitting.GaussianPrior.mu.%s or extraData.%s).'], p, p, fm);
                end
                if isfield(extraData, fs); sd = extraData.(fs); info.sd.(p) = 'map';
                elseif isfield(gp.sd, p);  sd = gp.sd.(p) * ones(dims); info.sd.(p) = gp.sd.(p);
                else; error('gpuMCRMWI:GaussianPriorInput', ['fitting.GaussianPrior.mode = ''user'': no width for %s ' ...
                            '(set fitting.GaussianPrior.sd.%s or extraData.%s).'], p, p, fs);
                end
                if any(~isfinite(sd(mask)) | sd(mask) <= 0) || any(~isfinite(mu(mask)))
                    error('gpuMCRMWI:GaussianPriorInput', 'Gaussian prior of %s: centre must be finite and width > 0 inside the mask.', p);
                end
                sd(~mask) = 1;
                extraData.(fm) = single(mu); extraData.(fs) = single(sd);
            end
        end

        % Gaussian prior, 'data' mode: centre = median, width = 1.4826 x MAD of the pass-1 maps over the mask, per label
        % value of 'labels' (if given; groups with < minVoxels voxels use the global value). Width floor 1e-3 x range.
        function [extraData, info] = gaussian_prior_data_maps(this, extraData, mask, fitting, fin, labels)
            gp = fitting.GaussianPrior; dims = size(mask, 1:3);
            info = struct('mode', 'data', 'params', {gp.params}, 'labels', [], 'mu', struct(), 'sd', struct(), 'nVoxels', struct());
            if isempty(labels); grp = ones(dims); else; grp = double(labels); end
            vals = unique(grp(mask)); vals = vals(:).'; if ~isempty(labels); info.labels = vals; end
            for k = 1:numel(gp.params)
                p = gp.params{k};
                if ~isfield(fin, p)
                    warning('gpuMCRMWI:GaussianPriorParam', 'fitting.GaussianPrior: %s is not a fitted parameter; ignored.', p); continue
                end
                i  = strcmp(this.modelParams, p); floorSD = 1e-3 * double(this.ub(i) - this.lb(i));
                x  = double(gather(fin.(p)));
                [muG, sdG] = gpuMCRMWI.median_mad(x(mask)); sdG = max(sdG, floorSD);
                mu = zeros(dims, 'single'); sd = ones(dims, 'single');
                info.mu.(p) = zeros(1, numel(vals)); info.sd.(p) = info.mu.(p); info.nVoxels.(p) = info.mu.(p);
                for g = 1:numel(vals)
                    sel = mask & grp == vals(g); n = nnz(sel);
                    if n >= gp.minVoxels
                        [m_, s_] = gpuMCRMWI.median_mad(x(sel)); s_ = max(s_, floorSD);
                    else
                        m_ = muG; s_ = sdG;
                        warning('gpuMCRMWI:GaussianPriorSmallGroup', 'Gaussian prior: label %g has %d voxels (< %d); global centre used.', vals(g), n, gp.minVoxels);
                    end
                    mu(sel) = m_; sd(sel) = s_;
                    info.mu.(p)(g) = m_; info.sd.(p)(g) = s_; info.nVoxels.(p)(g) = n;
                end
                info.globalMu.(p) = muG; info.globalSD.(p) = sdG;
                extraData.(['GaussianPriorMu' p]) = mu; extraData.(['GaussianPriorSD' p]) = sd;
                fprintf('Gaussian prior (data-driven) %s: centre %s, width %s\n', p, mat2str(info.mu.(p),4), mat2str(info.sd.(p),3));
            end
        end

        % segment data based on slice
        function [dataSeg, maskSeg, extraDataSeg] = slice_segment(this, data, mask, slice, extraData)

            dataSeg     = data(:,:,slice,:,:,:,:,:,:);
            maskSeg     = mask(:,:,slice);
            if ~isempty(extraData)
                fields      = fieldnames(extraData); 
                for kfield = 1:numel(fields)
                    extraDataSeg.(fields{kfield}) = extraData.(fields{kfield})(:,:,slice,:,:,:,:,:,:,:,:); 
                end
            else                                                    
                extraDataSeg = [];                 
            end

        end

    end

    methods(Static)
       
        %% signal

        % Bloch-McConnell 2-pool exchange steady-state signal based on analytical solution
        function [S0M, S0IEW] = model_BM_2T1_analytical(TR,true_famp,f,R1f,R1r,kfr)

            a = (-R1f-kfr);
            b = (1-f).*kfr./f;
            c = kfr;
            d = -R1r-b;
            
            % Eigenvalues. The discriminant equals (a-d)^2 + 4bc >= 0 (b, c >= 0); max(.,0) only catches single-precision
            % round-off below zero (k near its lower bound), which errors on the GPU, and leaves all other values unchanged.
            lambda1 = (((a+d) + sqrt(max((a+d).^2-4.*(a.*d-b.*c), 0)))./2);
            lambda2 = (((a+d) - sqrt(max((a+d).^2-4.*(a.*d-b.*c), 0)))./2);
            
            ELambda1TR = exp(lambda1.*TR);
            ELambda2TR = exp(lambda2.*TR);
            
            % exponential matrix elements
            e11 = (ELambda1TR.*(a-lambda2) - ELambda2TR.*(a-lambda1)) ./ (lambda1 - lambda2);
            e12 = b.*(ELambda1TR-ELambda2TR)./ (lambda1 - lambda2);
            e21 = c.*(ELambda1TR-ELambda2TR)./ (lambda1 - lambda2);
            e22 = (ELambda1TR.*(d-lambda2) - ELambda2TR.*(d-lambda1)) ./ (lambda1 - lambda2);
            
            % constant term
            C = sin(true_famp)./((1-(e22+e11).*cos(true_famp)+(e11.*e22-e21.*e12).*cos(true_famp).^2).*(a.*d-b.*c));
            
            ap = ((1-e22.*cos(true_famp)).*(e11-1) + e12.*e21.*cos(true_famp));
            bp = ((1-e22.*cos(true_famp)).*e12 + (e12.*cos(true_famp)).*(e22-1));
            cp = (e21.*cos(true_famp).*(e11-1) + (1-e11.*cos(true_famp)).*e21) ;
            dp = (e21.*cos(true_famp).*e12 + (1-e11.*cos(true_famp)).*(e22-1));
            
            S0IEW   = ((ap.*d-bp.*c).*R1f.*(1-f) + (-ap.*b+bp.*a).*R1r.*f).*C;
            S0M     = ((cp.*d-c.*dp).*R1f.*(1-f) + (-cp.*b+a.*dp).*R1r.*f).*C;
        
        end
        
        % Bloch non-exchanging 3-pool steady-state model
        function [S0MW, S0IEW] = model_Bloch_2T1(TR,M0MW,M0IEW,T1MW,T1IEW,true_famp)
        % s     : non-exchange steady-state signal, 1st dim: pool; 2nd dim: flip angles
        %
            S0MW    = M0MW  .* sin(true_famp) .* (1-exp(-TR./T1MW)) ./(1-cos(true_famp).*exp(-TR./T1MW));
            S0IEW   = M0IEW .* sin(true_famp) .* (1-exp(-TR./T1IEW))./(1-cos(true_famp).*exp(-TR./T1IEW));
    
        end

        % closed form single compartment solution
        function [R2star,S0,T2star] = R2star_trapezoidal(img,te)
            % disgard phase information
            img = double(abs(img));
            te  = double(te);
            
            dims = size(img);
            
            % main
            % Trapezoidal approximation of integration
            temp = 0;
            for k=1:dims(4)-1
                temp = temp+0.5*(img(:,:,:,k)+img(:,:,:,k+1))*(te(k+1)-te(k));
            end
            
            % very fast estimation
            T2star = temp./(img(:,:,:,1)-img(:,:,:,end));
                
            R2star = 1./T2star;

            S0 = img(1:(numel(img)/dims(end)))'.*exp(R2star(:)*te(1));
            if numel(S0) ~=1
                S0 = reshape(S0,dims(1:end-1));
            end
        end

        %% Utilities
        % check and set default fitting algorithm parameters
        function fitting2 = check_set_default(fitting,data)

            % get basic fitting setting check
            if ~isfield(fitting,'solver');      fitting.solver = 'askadam';        end

            % get basic fitting setting check
            if strcmpi(fitting.solver,'mcmc')

                % mcmc
                fitting2 = mcmc.check_set_default_basic(fitting);
                if ~isfield(fitting,'mcmcClass'); fitting2.mcmcClass = 'mcmc'; end

            else

                % askadam
                fitting2 = askadam.check_set_default_basic(fitting);
                if ~isfield(fitting,'initialLearnRate'); fitting2.initialLearnRate = 3e-3; end   % askadam: per-model learning-rate study (docs: askadam learning rate)
                if ~isfield(fitting,'decayRate');        fitting2.decayRate        = 5e-4; end
                % stopping: askadam's absolute loss threshold (tol 1e-3) is above the weighted, normalised loss of in vivo
                % data and stopped the fit after ~250 iterations with MWF still at its uniform start; tol and
                % convergenceValue as validated for in vivo MCR-MWI fits
                if ~isfield(fitting,'tol');              fitting2.tol              = 1e-4; end
                if ~isfield(fitting,'convergenceValue'); fitting2.convergenceValue = 1e-5; end
                % get customised fitting setting check
                if ~isfield(fitting,'regmap');      fitting2.regmap = 'MWF'; end
            end

            % check weighted sum of cost function
            if ~isfield(fitting,'isWeighted');      fitting2.isWeighted     = true; end
            if ~isfield(fitting,'weightMethod');    fitting2.weightMethod   = '1stecho'; end
            if ~isfield(fitting,'weightPower');     fitting2.weightPower    = 2; end
            if ~isfield(fitting,'start');           fitting2.start          = 'prior';          end
            
            % check hollow cylinder fibre model parameters
            if ~isfield(fitting,'DIMWI') || ~isfield(fitting.DIMWI,'isFitFreqMW');  fitting2.DIMWI.isFitFreqMW  = true; end
            if ~isfield(fitting,'DIMWI') || ~isfield(fitting.DIMWI,'isFitFreqIW');  fitting2.DIMWI.isFitFreqIW  = true; end
            if ~isfield(fitting,'DIMWI') || ~isfield(fitting.DIMWI,'isFitR2sEW');   fitting2.DIMWI.isFitR2sEW   = true; end
            if ~isfield(fitting,'DIMWI') || ~isfield(fitting.DIMWI,'isFitIWF');     fitting2.DIMWI.isFitIWF     = true; end

            if ~isfield(fitting,'isFitExchange');   fitting2.isFitExchange  = true; end
            if ~isfield(fitting,'isEPG');           fitting2.isEPG          = true; end

            % get customised fitting setting check

            if ~isfield(fitting,'isComplex');   fitting2.isComplex = true; end

            if isreal(data);    fitting2.isComplex = false;  end

            % get ANN paths
            scriptPath = fileparts(mfilename('fullpath'));
            if ~isfield(fitting,'epgx_phase_ann');   fitting2.epgx_phase_ann  = fullfile(scriptPath,'EPGXgen_net','MCRMWI_MLP_EPGX_RFphase50_T1M234_phase.mat');  end
            if ~isfield(fitting,'epgx_mag_ann');     fitting2.epgx_mag_ann    = fullfile(scriptPath,'EPGXgen_net','MCRMWI_MLP_EPGX_RFphase50_T1M234_magn.mat');  end

            if ~isfield(fitting,'isMultiStep');     fitting2.isMultiStep    = false;  end

            % opt-in priors (askadam): HCFM frequency prior and R2*EW >= R2*IW order penalty; off by default
            hcDefault = struct('lambda',0,'isFibreOrientation',false,'dchi_i',0.03,'dchi_a',0.03,'dE',0.015,'sigmaMin',0.5);
            if ~isfield(fitting,'HCFMprior'); fitting2.HCFMprior = struct(); end
            for f = fieldnames(hcDefault).'
                if ~isfield(fitting2.HCFMprior,f{1}); fitting2.HCFMprior.(f{1}) = hcDefault.(f{1}); end
            end
            if ~isfield(fitting,'R2sEWgeIW') || ~isfield(fitting.R2sEWgeIW,'lambda'); fitting2.R2sEWgeIW.lambda = 0; end
            % Gaussian prior on chosen parameters: 'data' (two-step, centres from a fit without it) or 'user' centres
            if ~isfield(fitting,'GaussianPrior'); fitting2.GaussianPrior = struct(); end
            gpDefault = struct('lambda',0,'mode','data','params',{{'R2sMW','kIEWM'}},'mu',struct(),'sd',struct(),'minVoxels',100);
            for f = fieldnames(gpDefault).'
                if ~isfield(fitting2.GaussianPrior,f{1}); fitting2.GaussianPrior.(f{1}) = gpDefault.(f{1}); end
            end
            gp = fitting2.GaussianPrior;
            if ischar(gp.params) || isstring(gp.params); gp.params = cellstr(gp.params); end
            gp.params = gp.params(:).';
            if ~any(strcmpi(gp.mode,{'data','user'}))
                error('gpuMCRMWI:GaussianPriorInput','fitting.GaussianPrior.mode must be ''data'' or ''user''.');
            end
            gp.mode = lower(char(gp.mode));
            if any(ismember(gp.params,{'S0','dfreqBKG','dpini'}))
                error('gpuMCRMWI:GaussianPriorInput','fitting.GaussianPrior.params: S0, dfreqBKG and dpini are not supported.');
            end
            % default user centres and widths (physical units): R2sMW 100 +/- 17 1/s, kIEWM 2 +/- 1 1/s
            userDefault = struct('mu',struct('R2sMW',100,'kIEWM',2),'sd',struct('R2sMW',17,'kIEWM',1));
            for f = fieldnames(userDefault.mu).'
                if ~isfield(gp.mu,f{1}); gp.mu.(f{1}) = userDefault.mu.(f{1}); end
                if ~isfield(gp.sd,f{1}); gp.sd.(f{1}) = userDefault.sd.(f{1}); end
            end
            for f = fieldnames(gp.sd).'
                if any(gp.sd.(f{1})(:) <= 0)
                    error('gpuMCRMWI:GaussianPriorInput','fitting.GaussianPrior.sd.%s must be > 0.', f{1});
                end
            end
            fitting2.GaussianPrior = gp;
            if fitting2.HCFMprior.lambda < 0 || fitting2.R2sEWgeIW.lambda < 0 || fitting2.GaussianPrior.lambda < 0
                error('gpuMCRMWI:priorLambda','fitting.HCFMprior.lambda, fitting.R2sEWgeIW.lambda and fitting.GaussianPrior.lambda must be >= 0.');
            end
            if strcmpi(fitting2.solver,'mcmc') && (fitting2.HCFMprior.lambda > 0 || fitting2.R2sEWgeIW.lambda > 0 || fitting2.GaussianPrior.lambda > 0)
                error('gpuMCRMWI:priorAskadamOnly', ...
                    'fitting.HCFMprior, fitting.R2sEWgeIW and fitting.GaussianPrior are available for the askadam solver only (set their lambda to 0 for mcmc).');
            end

        end

        function display_algorithm_info(fitting)
            %%%%%%%%%% 3. display some algorithm parameters %%%%%%%%%%
            disp('--------------');
            disp('Fitting option');
            disp('--------------');
            % type of fitting
            if fitting.isComplex
                disp('Fitting with complex-valued data');
            else 
                disp('Fitting with magnitude data');
            end

            disp('Cost function options:');
            if fitting.isWeighted
                disp('Cost function weighted by echo intensity: True');
                disp(['Weighting method: ' fitting.weightMethod]);
                if strcmpi(fitting.weightMethod,'1stEcho')
                    disp(['Weighting power: ' num2str(fitting.weightPower)]);
                end
            else
                disp('Cost function weighted by echo intensity: False');
            end

            disp('----------');
            disp('T1 options');
            disp('----------');
            if ~fitting.isFitExchange
                disp('Fit exchange  : False');
            else
                disp('Fit exchange  : True');
            end
            if ~fitting.isEPG
                disp('Use EGP-X     : False');
            else
                disp('Use EGP-X     : True');
            end

            disp('------------------------------------');
            disp('Diffusion informed MWI model options');
            disp('------------------------------------');
            if ~fitting.DIMWI.isFitIWF
                disp('Fit intra-axonal volume fraction  : False');
            else
                disp('Fit intra-axonal volume fraction  : True');
            end
            if ~fitting.DIMWI.isFitFreqMW
                disp('Fit frequency - myelin water      : False');
            else
                disp('Fit frequency - myelin water      : True');
            end
            if ~fitting.DIMWI.isFitFreqIW
                disp('Fit frequency - intra-axonal water: False');
            else
                disp('Fit frequency - intra-axonal water: True');
            end
            if ~fitting.DIMWI.isFitR2sEW
                disp('Fit R2* - extra-cellular water    : False');
            else
                disp('Fit R2* - extra-cellular water    : True');
            end

            if (isfield(fitting,'HCFMprior') && fitting.HCFMprior.lambda > 0) || (isfield(fitting,'R2sEWgeIW') && fitting.R2sEWgeIW.lambda > 0) || ...
                    (isfield(fitting,'GaussianPrior') && fitting.GaussianPrior.lambda > 0)
                disp('------------------------------------');
                disp('Priors (askadam)');
                disp('------------------------------------');
                if fitting.HCFMprior.lambda > 0
                    p = fitting.HCFMprior;
                    if p.isFibreOrientation; src = 'fibre orientations'; else; src = 'orientation-averaged'; end
                    fprintf('HCFM frequency prior: lambda %g, %s, dchi_i %g ppm, dchi_a %g ppm, dE %g ppm, sigmaMin %g Hz\n', ...
                            p.lambda, src, p.dchi_i, p.dchi_a, p.dE, p.sigmaMin);
                end
                if fitting.R2sEWgeIW.lambda > 0
                    fprintf('R2*EW >= R2*IW penalty: lambda %g\n', fitting.R2sEWgeIW.lambda);
                end
                if isfield(fitting,'GaussianPrior') && fitting.GaussianPrior.lambda > 0
                    if strcmp(fitting.GaussianPrior.mode,'data'); src = 'data-driven (two-step)'; else; src = 'user centres'; end
                    fprintf('Gaussian prior: lambda %g, %s, on %s\n', fitting.GaussianPrior.lambda, src, strjoin(fitting.GaussianPrior.params, ', '));
                end
            end

            disp('------------------------------------');

        end

        % remove the fibre inputs of the HCFM prior (set by validate_data) from extraData
        function [extraData, priorFO, gpMaps] = take_prior_inputs(extraData)
            priorFO = []; gpMaps = struct();
            if isstruct(extraData)
                f = fieldnames(extraData); f = f(startsWith(f, 'GaussianPrior'));
                for k = 1:numel(f); gpMaps.(f{k}) = extraData.(f{k}); end
                if ~isempty(f); extraData = rmfield(extraData, f); end
            end
            if isstruct(extraData) && isfield(extraData,'hcfmPriorTheta')
                priorFO   = struct('theta', extraData.hcfmPriorTheta, 'ff', extraData.hcfmPriorFF);
                extraData = rmfield(extraData, {'hcfmPriorTheta','hcfmPriorFF'});
            end
        end

        % regulariser of the opt-in priors (askadam userfuncCell{2})
        %   loss_reg = TV (askadam default, if fitting.lambda > 0)
        %            + lambda_HCFM * mean_v [ (freqMW - fMW)^2 / var_MW + (freqIW - fIW)^2 / var_IW ]
        %            + lambda_order * mean_v max(0, R2sIW - R2sEW)^2
        %            + lambda_Gauss * sum_p mean_v ((theta_p - mu_p) / sd_p)^2
        function loss = prior_regulariser(parameters, tvInput, hc, ord, gp)
            loss = spatial_total_variation(parameters, tvInput{:});
            if hc.lambda > 0
                loss = loss + gpuMCRMWI.hcfm_prior_loss(parameters, hc);
            end
            if ord.lambda > 0
                loss = loss + ord.lambda * mean(max(parameters.R2sIW(:) - parameters.R2sEW(:), 0).^2);
            end
            if nargin > 4 && gp.lambda > 0
                loss = loss + gpuMCRMWI.gaussian_prior_loss(parameters, gp);
            end
        end

        % Gaussian prior: lambda * sum over penalised parameters of mean_v ((theta - mu) / sd)^2 (physical units)
        function loss = gaussian_prior_loss(parameters, gp)
            loss = 0;
            for k = 1:numel(gp.names)
                p = gp.names{k};
                loss = loss + mean(((parameters.(p)(:) - gp.mu.(p)(:)) ./ gp.sd.(p)(:)).^2);
            end
            loss = gp.lambda * loss;
        end

        % median and robust SD (1.4826 x median absolute deviation); no Statistics Toolbox
        function [mu, sd] = median_mad(x)
            x = x(isfinite(x)); mu = median(x); sd = 1.4826 * median(abs(x - mu));
        end

        % HCFM frequency prior (Wharton & Bowtell, PNAS 2012), frequencies in ppm.
        % g-ratio from the current MWF and IWF (as in FWD). Centre: HCFM at sin^2(theta) of each fibre, weighted by the
        % fibre fractions (hc.s2, hc.w), or at the orientation average sin^2 = 2/3. Variance: sigmaMin^2 + uncertainty of
        % chi_i, chi_a and E propagated to the frequency + spread over the fibres (or over isotropic orientations, 4/45).
        function loss = hcfm_prior_loss(parameters, hc)
            mwf = parameters.MWF(:);
            if isfield(hc,'iwf'); iwf = hc.iwf(:); else; iwf = parameters.IWF(:); end
            va  = (1 - mwf) .* iwf;                     % axon volume (relative)
            vm  = mwf ./ hc.rho;                        % myelin volume (relative)
            g   = sqrt(va ./ (va + vm));
            g   = min(max(g, 0.05), 0.99);              % keep c1 and log(1/g) finite
            c1  = 1/4 - (3/2) .* (g.^2 ./ (1 - g.^2)) .* log(1 ./ g.^2);
            L   = log(1 ./ g);
            if isfield(hc,'s2')
                fMWk = (hc.x_i/2) .* (2/3 - hc.s2) + (hc.x_a/2) .* (c1 .* hc.s2 - 1/3) + hc.E;   % [Nv, nF]
                fIWk = (3*hc.x_a/4) .* hc.s2 .* L;
                fMW  = sum(hc.w .* fMWk, 2);
                fIW  = sum(hc.w .* fIWk, 2);
                sw   = sum(hc.w .* hc.s2, 2);
                dMWi = (2/3 - sw)/2;  dMWa = (c1 .* sw - 1/3)/2;  dIWa = (3/4) .* sw .* L;
                spMW = sum(hc.w .* (fMWk - fMW).^2, 2);
                spIW = sum(hc.w .* (fIWk - fIW).^2, 2);
            else
                s    = 2/3;
                fMW  = (hc.x_i/2) .* (2/3 - s) + (hc.x_a/2) .* (c1 .* s - 1/3) + hc.E;
                fIW  = (3*hc.x_a/4) .* s .* L;
                dMWi = 0;  dMWa = (c1 .* s - 1/3)/2;  dIWa = (3/4) .* s .* L;
                spMW = (-hc.x_i/2 + (hc.x_a/2) .* c1).^2 .* (4/45);
                spIW = ((3*hc.x_a/4) .* L).^2 .* (4/45);
            end
            loss = 0;
            if hc.isFreqMW
                vMW  = hc.sigmaMin^2 + (dMWi .* hc.dchi_i).^2 + (dMWa .* hc.dchi_a).^2 + hc.dE^2 + spMW;
                loss = loss + mean((parameters.freqMW(:) - fMW).^2 ./ vMW);
            end
            if hc.isFreqIW
                vIW  = hc.sigmaMin^2 + (dIWa .* hc.dchi_a).^2 + spIW;
                loss = loss + mean((parameters.freqIW(:) - fIW).^2 ./ vIW);
            end
            loss = hc.lambda * loss;
        end

        function theta = AngleBetweenV1MapAndB0(v1,b0dir)
        %
        % Input
        % --------------
        % v1            : 4D fibre orientation map in vector form
        % b0dir         : 1D vector of B0 direction
        %
        % Output
        % --------------
        % theta         : 3D angle map, in rad
        %
        % Description:
        %
        % Kwok-shing Chan @ DCCN
        % k.chan@donders.ru.nl
        % Date created: 20 March 2019
        % Date last modified: 25 October 2019
        %
        %

            % replicate B0 direction to all voxels
            b0dirmap = permute(repmat(b0dir(:),1,size(v1,1),size(v1,2),size(v1,3)),[2 3 4 1]);
            % compute angle between B0 direction and fibre orientation
            theta = atan2(vecnorm(cross(v1,b0dirmap),2,4), dot(v1,b0dirmap,4));
            
            % make sure the angle is in range [0, pi/2]
            theta(theta> (pi/2)) = pi - theta(theta> (pi/2));
        
        end
    
    end
end