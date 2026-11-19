classdef SmokeFit_MCRMWITest < matlab.unittest.TestCase
    % Tier-2 smoke test for gpuMCRMWI: fit a tiny synthetic complex,
    % variable-flip-angle, multi-echo GRE dataset and check the fit runs
    % and produces finite output. Modeled directly on
    % MCRMWI/demo_gpuMCRMWI_noisePropagation.m, shrunk from 1e3 voxels /
    % 15 echoes / 7 flip angles down to a handful of each for speed.
    %
    % This is the heaviest-setup model in the suite: it loads the
    % bundled pretrained EPG-X MLP weights
    % (MCRMWI/EPGXgen_net/MCRMWI_MLP_EPGX_RFphase50_T1M234_{magn,phase}.mat)
    % to forward-simulate ground truth via FWD(); estimate() itself
    % auto-loads those same weights internally, so it doesn't need them
    % passed in.
    %
    % Kwok-Shing Chan @ MGH

    methods (TestClassSetup)
        function addGacellePath(testCase)
            testsDir    = fileparts(mfilename('fullpath'));
            projectRoot = fileparts(testsDir);
            addpath(projectRoot);
            addpath_gacelle(projectRoot);
        end
    end

    methods (Test)
        function testAskadamFitRunsAndIsFinite(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            objGPU = gpuMCRMWI(te, tr, fa, fixed_params);

            fitting              = [];
            fitting.solver       = 'askadam';
            fitting              = objGPU.check_set_default(fitting, y);
            fitting.start        = 'prior';
            fitting.iteration    = 30;

            objGPU = gpuMCRMWI(te, tr, fa, fixed_params);
            out    = objGPU.estimate(y, mask, extraData, fitting);

            testCase.verifyTrue(isfield(out, 'final'));
            for name = {'S0', 'MWF', 'IWF', 'R2sMW', 'R2sIW', 'R2sEW', 'R1IEW', 'kIEWM'}
                testCase.verifyTrue(isfield(out.final, name{1}));
                testCase.verifyTrue(all(isfinite(out.final.(name{1})(:))));
            end
        end

        function testAskadamNoExchangePerFlipAngleInputs(testCase)
            % isFitExchange = false with complex data and a per-flip-angle initial phase ([x,y,z,1,Nfa], as in the
            % per-FA phase setup): the non-exchange T1 model must receive the flip angles on dimension 5 like the rest
            % of FWD (regression test: shiftdim moved them to another dimension, so the output had the wrong size)
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            extraData.pini = repmat(extraData.pini, [1 1 1 1 numel(fa)]);
            fitting = struct('solver', 'askadam', 'iteration', 30, 'start', 'prior', 'isFitExchange', false);
            out = gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, fitting);
            for name = {'S0', 'MWF', 'IWF', 'R2sMW', 'R1IEW'}
                testCase.verifyEqual(size(out.final.(name{1}), 1:3), size(mask, 1:3), name{1});
                testCase.verifyTrue(all(isfinite(out.final.(name{1})(:))), name{1});
            end
        end

        function testHCFMPriorLossMatchesHCFMClass(testCase)
            % (no GPU) the prior centre equals the HCFM class prediction: zero loss at the HCFM frequencies, and
            % lambda * (offset/sigma)^2 for a known freqMW offset when the width is the floor only
            [~, ~, ~, te, ~, ~, fp] = SmokeFit_MCRMWITest.params();
            obj = gpuMCRMWI(te, 50e-3, [5 20 50], fp);
            mwf = 0.12; iwf = 0.6; g = sqrt((1-mwf)*iwf / ((1-mwf)*iwf + mwf/obj.rho_mw));
            hf  = HCFM(te, obj.B0); thetaAvg = asin(sqrt(2/3)); toPPM = 1/(obj.B0*obj.gyro);
            fMW = hf.FrequencyMyelin(obj.x_i, obj.x_a, g, thetaAvg, obj.E) * toPPM;
            fIW = hf.FrequencyAxon(obj.x_a, g, thetaAvg) * toPPM;
            hc  = struct('lambda', 2, 'x_i', obj.x_i, 'x_a', obj.x_a, 'E', obj.E, 'rho', obj.rho_mw, 'dchi_i', 0, 'dchi_a', 0, ...
                         'dE', 0, 'sigmaMin', 1*toPPM, 'isFreqMW', true, 'isFreqIW', true);
            % no width from constants and orientations other than the floor: measured orientation at sin^2 = 2/3, one fibre
            hc.s2 = sin(thetaAvg)^2; hc.w = 1;
            pars = struct('MWF', mwf, 'IWF', iwf, 'freqMW', fMW, 'freqIW', fIW);
            testCase.verifyLessThan(abs(gpuMCRMWI.hcfm_prior_loss(pars, hc)), 1e-10);
            pars.freqMW = fMW + 3*toPPM;                                   % 3 Hz off, sigma = 1 Hz
            testCase.verifyEqual(double(gpuMCRMWI.hcfm_prior_loss(pars, hc)), 2*9, 'RelTol', 1e-5);   % single-precision object constants
            % measured angles: centre = fraction-weighted HCFM prediction of two fibres
            th = [0.3 1.2]; w = [0.7 0.3];
            hc.s2 = sin(th).^2; hc.w = w;
            pars.freqMW = sum(w .* (hf.FrequencyMyelin(obj.x_i, obj.x_a, g, th, obj.E) * toPPM));
            pars.freqIW = sum(w .* (hf.FrequencyAxon(obj.x_a, g, th) * toPPM));
            testCase.verifyLessThan(abs(gpuMCRMWI.hcfm_prior_loss(pars, hc)), 1e-10);
        end

        function testPriorLambdaZeroIsDefault(testCase)
            % explicit lambda = 0 for both priors gives bitwise the default fit
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            f0 = struct('solver', 'askadam', 'iteration', 30, 'start', 'prior');
            out0 = gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, f0);
            f1 = f0; f1.HCFMprior = struct('lambda', 0, 'isFibreOrientation', true); f1.R2sEWgeIW = struct('lambda', 0);
            f1.GaussianPrior = struct('lambda', 0, 'mode', 'user', 'params', {{'R2sMW','IWF'}});
            out1 = gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, f1);
            for name = fieldnames(out0.final).'
                testCase.verifyTrue(isequaln(out0.final.(name{1}), out1.final.(name{1})), name{1});
            end
        end

        function testHCFMPriorOrientationAveraged(testCase)
            % option 1: a strong orientation-averaged prior pulls the frequencies towards the HCFM centre
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            f0 = struct('solver', 'askadam', 'iteration', 100, 'start', 'prior');
            out0 = gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, f0);
            f1 = f0; f1.HCFMprior.lambda = 1;
            obj = gpuMCRMWI(te, tr, fa, fixed_params);
            out1 = obj.estimate(y, mask, extraData, f1);
            for name = {'MWF', 'IWF', 'freqMW', 'freqIW'}
                testCase.verifyTrue(all(isfinite(out1.final.(name{1})(:))), name{1});
            end
            hc = struct('lambda', 1, 'x_i', obj.x_i, 'x_a', obj.x_a, 'E', obj.E, 'rho', obj.rho_mw, 'dchi_i', 0.03, 'dchi_a', 0.03, ...
                        'dE', 0.015, 'sigmaMin', 0.5/(obj.B0*obj.gyro), 'isFreqMW', true, 'isFreqIW', true);
            p0 = structfun(@(v) double(v(:)), out0.final, 'UniformOutput', false);
            p1 = structfun(@(v) double(v(:)), out1.final, 'UniformOutput', false);
            testCase.verifyLessThan(gpuMCRMWI.hcfm_prior_loss(p1, hc), gpuMCRMWI.hcfm_prior_loss(p0, hc));
        end

        function testHCFMPriorFibreOrientationAndOrderPenalty(testCase)
            % option 2 with two fibre populations, together with the R2*EW >= R2*IW penalty
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            N = size(y, 2);
            extraData.ff    = cat(4, 0.7*ones(1, N), 0.3*ones(1, N));
            extraData.theta = cat(4, 0.3*ones(1, N), 1.2*ones(1, N));
            f0 = struct('solver', 'askadam', 'iteration', 100, 'start', 'prior');
            out0 = gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, f0);
            f1 = f0; f1.HCFMprior = struct('lambda', 1e-3, 'isFibreOrientation', true); f1.R2sEWgeIW.lambda = 1;
            out1 = gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, f1);
            for name = {'S0', 'MWF', 'IWF', 'R2sMW', 'R2sIW', 'R2sEW', 'freqMW', 'freqIW', 'R1IEW', 'kIEWM'}
                testCase.verifyTrue(all(isfinite(out1.final.(name{1})(:))), name{1});
            end
            viol = @(o) mean(max(o.final.R2sIW(:) - o.final.R2sEW(:), 0));
            testCase.verifyLessThanOrEqual(viol(out1), viol(out0) + 1e-6);
        end

        function testPriorsAskadamOnly(testCase)
            [y, ~, ~, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.params();
            obj = gpuMCRMWI(te, tr, fa, fixed_params);
            f = struct('solver', 'mcmc', 'HCFMprior', struct('lambda', 1));
            testCase.verifyError(@() obj.check_set_default(f, y), 'gpuMCRMWI:priorAskadamOnly');
            f = struct('solver', 'mcmc', 'R2sEWgeIW', struct('lambda', 1));
            testCase.verifyError(@() obj.check_set_default(f, y), 'gpuMCRMWI:priorAskadamOnly');
            f = struct('solver', 'mcmc', 'GaussianPrior', struct('lambda', 1));
            testCase.verifyError(@() obj.check_set_default(f, y), 'gpuMCRMWI:priorAskadamOnly');
        end

        function testGaussianPriorLossAndDefaults(testCase)
            % (no GPU) regulariser value for a known offset; defaults of the 'user' mode; input checks
            gp = struct('lambda', 3, 'names', {{'R2sMW','kIEWM'}}, ...
                        'mu', struct('R2sMW', [100; 100], 'kIEWM', [2; 2]), 'sd', struct('R2sMW', [10; 20], 'kIEWM', [1; 1]));
            pars = struct('MWF', [0.1 0.1], 'R2sMW', [110 80], 'kIEWM', [2 4]);
            tv = {true(1,2), {0}, {'MWF'}, '2D', [2 2 2]};
            off = struct('lambda', 0);
            expected = 3 * (mean([1 1]) + mean([0 4]));     % ((110-100)/10)^2 = 1, ((80-100)/20)^2 = 1; k: 0, 4
            testCase.verifyEqual(double(gpuMCRMWI.prior_regulariser(pars, tv, off, off, gp)), expected, 'AbsTol', 1e-12);
            [y, ~, ~, te, tr, fa, fp] = SmokeFit_MCRMWITest.params();
            obj = gpuMCRMWI(te, tr, fa, fp);
            f = obj.check_set_default(struct('GaussianPrior', struct('mode', 'user')), y);
            testCase.verifyEqual(f.GaussianPrior.lambda, 0);
            testCase.verifyEqual(f.GaussianPrior.params, {'R2sMW','kIEWM'});
            testCase.verifyEqual([f.GaussianPrior.mu.R2sMW f.GaussianPrior.sd.R2sMW f.GaussianPrior.mu.kIEWM f.GaussianPrior.sd.kIEWM], [100 17 2 1]);
            testCase.verifyError(@() obj.check_set_default(struct('GaussianPrior', struct('lambda', 1, 'mode', 'x')), y), 'gpuMCRMWI:GaussianPriorInput');
            testCase.verifyError(@() obj.check_set_default(struct('GaussianPrior', struct('lambda', 1, 'sd', struct('R2sMW', 0))), y), 'gpuMCRMWI:GaussianPriorInput');
            testCase.verifyError(@() obj.check_set_default(struct('GaussianPrior', struct('lambda', 1, 'params', {{'S0'}})), y), 'gpuMCRMWI:GaussianPriorInput');
        end

        function testGaussianPriorUserMode(testCase)
            % a strong user prior pulls R2sMW towards its centre; a parameter without default centre needs one
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            f0 = struct('solver', 'askadam', 'iteration', 100, 'start', 'prior');
            out0 = gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, f0);
            f1 = f0; f1.GaussianPrior = struct('lambda', 1, 'mode', 'user', 'params', {{'R2sMW'}}, 'mu', struct('R2sMW', 120), 'sd', struct('R2sMW', 5));
            out1 = gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, f1);
            testCase.verifyLessThan(median(abs(out1.final.R2sMW(:) - 120)), median(abs(out0.final.R2sMW(:) - 120)));
            testCase.verifyEqual(out1.GaussianPrior.mu.R2sMW, 120);
            testCase.verifyFalse(isfield(out1, 'firstPass'));
            f2 = f0; f2.GaussianPrior = struct('lambda', 1, 'mode', 'user', 'params', {{'IWF'}});
            testCase.verifyError(@() gpuMCRMWI(te, tr, fa, fixed_params).estimate(y, mask, extraData, f2), 'gpuMCRMWI:GaussianPriorInput');
        end

        function testGaussianPriorDataModeLabels(testCase)
            % 'data' mode with two labels: two centres per parameter = median of the first-pass maps per label
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            N = size(y, 2); extraData.priorLabels = reshape([ones(1, N/2), 2*ones(1, N - N/2)], [1 N]);
            f = struct('solver', 'askadam', 'iteration', 30, 'start', 'prior');
            f.GaussianPrior = struct('lambda', 1e-3, 'mode', 'data', 'minVoxels', 1);
            obj = gpuMCRMWI(te, tr, fa, fixed_params);
            out = obj.estimate(y, mask, extraData, f);
            testCase.verifyTrue(isfield(out, 'firstPass') && isfield(out.firstPass, 'final'));
            testCase.verifyEqual(out.GaussianPrior.labels, [1 2]);
            for p = {'R2sMW', 'kIEWM'}
                x = double(out.firstPass.final.(p{1})); lab = extraData.priorLabels;
                for g = 1:2
                    xg = x(lab == g); i = strcmp(obj.modelParams, p{1});
                    sdExp = max(1.4826 * median(abs(xg - median(xg))), 1e-3 * double(obj.ub(i) - obj.lb(i)));
                    testCase.verifyEqual(out.GaussianPrior.mu.(p{1})(g), median(xg), 'RelTol', 1e-5);
                    testCase.verifyEqual(out.GaussianPrior.sd.(p{1})(g), sdExp, 'RelTol', 1e-5);
                end
                testCase.verifyTrue(all(isfinite(out.final.(p{1})(:))));
            end
        end

        function testMCMCComplexFitRunsAndIsFinite(testCase)
            % MH on complex data with 3 flip angles: dfreqBKG is sampled per flip angle (dfreqBKG1..3) and
            % returned as dfreqBKG [x,y,z,Nfa] in the metric maps
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            fitting = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', 100, 'burnin', 0.1, ...
                             'metric', {{'mean', 'std'}}, 'start', 'prior');
            objGPU = gpuMCRMWI(te, tr, fa, fixed_params);
            out    = objGPU.estimate(y, mask, extraData, fitting);
            for name = {'S0', 'MWF', 'IWF', 'R2sMW', 'R2sIW', 'R2sEW', 'R1IEW', 'kIEWM', 'dpini', 'noise'}
                testCase.verifyTrue(all(isfinite(out.mean.(name{1})(:))), name{1});
            end
            testCase.verifyEqual(size(out.mean.dfreqBKG, 4), numel(fa));
            testCase.verifyTrue(all(isfinite(out.mean.dfreqBKG(:))));
            testCase.verifyTrue(isfield(out.posterior, 'dfreqBKG1'));
        end

        function testMCMCMagnitudeFitRunsAndIsFinite(testCase)
            % MH on magnitude data (no dfreqBKG/dpini); step must stay aligned with the remaining parameters
            gacelletest.assumeGPU(testCase);
            [y, mask, extraData, te, tr, fa, fixed_params] = SmokeFit_MCRMWITest.data();
            fitting = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', 100, 'burnin', 0.1, ...
                             'metric', {{'mean'}}, 'start', 'prior');
            objGPU = gpuMCRMWI(te, tr, fa, fixed_params);
            out    = objGPU.estimate(abs(y), mask, extraData, fitting);
            testCase.verifyFalse(isfield(out.mean, 'dfreqBKG'));
            for name = {'S0', 'MWF', 'IWF', 'R2sMW', 'kIEWM', 'noise'}
                testCase.verifyTrue(all(isfinite(out.mean.(name{1})(:))), name{1});
            end
        end
    end

    methods (Static)
        function [y, mask, extraData, te, tr, fa, fixed_params] = params()
            % acquisition and fixed parameters only (no GPU): y is a complex placeholder for check_set_default
            Nt = 5; tr = 45e-3; te = linspace(1.5e-3, tr - 3e-3, Nt); fa = [5, 20, 50];
            fixed_params = struct('B0', 3, 'rho_mw', 0.36/0.86, 'E', 0.02, 'x_i', -0.1, 'x_a', -0.1, 'B0dir', [0;0;1], 't1_mw', 234e-3);
            y = complex(ones(1, 2, 1, Nt, numel(fa)), 0.1); mask = true(1, 2); extraData = struct();
        end

        function [y, mask, extraData, te, tr, fa, fixed_params] = data()
            % tiny synthetic complex VFA multi-echo GRE dataset, [1, Nsample, 1, Nt, Nfa]
            seed = 1; rng(seed); gpurng(seed);

            Nsample = 4;
            Nt      = 5;
            TE1     = 1.5e-3; tr = 45e-3;
            te      = linspace(TE1, tr - 3e-3, Nt);
            fa      = [5, 20, 50];
            Nfa     = numel(fa);

            kappa_mw  = 0.36; kappa_iew = 0.86; % Jung, NI., water densities
            fixed_params.B0     = 3;
            fixed_params.rho_mw = kappa_mw / kappa_iew;
            fixed_params.E      = 0.02;
            fixed_params.x_i    = -0.1;
            fixed_params.x_a    = -0.1;
            fixed_params.B0dir  = [0; 0; 1];
            fixed_params.t1_mw  = 234e-3;

            objGPU = gpuMCRMWI(te, tr, fa, fixed_params);

            pars.S0      = 0.5  + 1.5  * rand(1, Nsample);
            pars.MWF     = 1e-8 + 0.25 * rand(1, Nsample);
            pars.IWF     = 0.2  + 0.6  * rand(1, Nsample);
            pars.R2sMW   = 1/20e-3 - (1/20e-3 - 1/5e-3)   * rand(1, Nsample);
            pars.R2sIW   = min(1/120e-3 - (1/120e-3 - 1/60e-3) * rand(1, Nsample), 50);
            pars.R2sEW   = min(pars.R2sIW + 20 * rand(1, Nsample), 50);
            pars.freqMW  = (0 + 15 * rand(1, Nsample)) / (objGPU.B0 * objGPU.gyro);
            pars.freqIW  = (-4 + 4 * rand(1, Nsample)) / (objGPU.B0 * objGPU.gyro);
            pars.R1IEW   = 1/2.5 + (1/0.8 - 1/2.5) * rand(1, Nsample);
            pars.kIEWM   = 1e-6 + 2 * rand(1, Nsample);
            pars.dpini   = -1 + 2 * rand(1, Nsample);
            pars.dfreqBKG = -0.05 + 0.1 * rand(1, Nsample, 1, 1, Nfa);

            fitting = [];
            fitting.DIMWI.isFitIWF    = true;
            fitting.DIMWI.isFitFreqMW = true;
            fitting.DIMWI.isFitFreqIW = true;
            fitting.DIMWI.isFitR2sEW  = true;
            fitting.isFitExchange     = true;
            fitting.isEPG             = true;
            fitting.isComplex         = true;

            spatialSize = size(pars.S0, 1:3); % [1, Nsample, 1]
            extraData.freqBKG = zeros(spatialSize);
            extraData.pini    = zeros(spatialSize);
            extraData.ff      = ones(spatialSize);
            extraData.theta   = zeros(spatialSize);
            extraData.b1      = ones(spatialSize);

            epgxDir    = fullfile(fileparts(fileparts(mfilename('fullpath'))), 'MCRMWI', 'EPGXgen_net');
            dlnet_magn  = load(fullfile(epgxDir, 'MCRMWI_MLP_EPGX_RFphase50_T1M234_magn.mat'));
            dlnet_phase = load(fullfile(epgxDir, 'MCRMWI_MLP_EPGX_RFphase50_T1M234_phase.mat'));
            dlnet_magn.dlnet.alpha  = 0.01;
            dlnet_phase.dlnet.alpha = 0.01;

            mask = true(spatialSize);

            Sgpu_GT = gather(extractdata(objGPU.FWD(pars, fitting, extraData, dlnet_phase.dlnet, dlnet_magn.dlnet)));
            Sgpu_GT = reshape(utils.reshape_GD2ND(Sgpu_GT, mask), [1 Nsample 1 Nt Nfa 2]);
            Sgpu_GT = Sgpu_GT(:, :, :, :, :, 1) + 1i * Sgpu_GT(:, :, :, :, :, 2);

            noiseSigma = mean(pars.S0) / 100;
            y = Sgpu_GT + noiseSigma * randn(size(Sgpu_GT)) + 1i * noiseSigma * randn(size(Sgpu_GT));
        end
    end
end
