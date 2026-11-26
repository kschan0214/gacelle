classdef SmokeFit_SANDITest < matlab.unittest.TestCase
    % Tier-2 smoke test for gpuSANDI: fit a tiny synthetic multi-shell DWI
    % dataset and check the fit runs and produces finite output. Modeled
    % on SANDI/demo_gpuSANDI_NoisePropagation.m, shrunk from 1e3 voxels
    % down to a handful for speed. Uses the (data, mask, extraData,
    % fitting) argument order (fixed to match every other model class).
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

            seed = 1; rng(seed); gpurng(seed);

            Nsample       = 8;
            Ds            = 3;
            pulseType     = 'wide';
            bval_sorted   = [0.05, 0.3, 0.8, 1.5, 2.3, 3.5];
            BDELTA_sorted = 13 * ones(size(bval_sorted));
            ldelta_sorted = 6  * ones(size(bval_sorted));

            pars.f  = 0.1 + 0.7 * rand(1, Nsample);
            pars.Da = 1.5 + 1.5 * rand(1, Nsample);
            pars.De = 0.5 + 1.0 * rand(1, Nsample);
            pars.Rs = 5   + 5   * rand(1, Nsample);
            pars.fs = 0.1 + 0.7 * rand(1, Nsample);

            objGPU = gpuSANDI(bval_sorted, ldelta_sorted, BDELTA_sorted, Ds);
            s      = objGPU.FWD(pars, pulseType);
            noise  = 1 / 50;
            y      = s + noise * randn(size(s));
            y      = permute(y, [3 2 4 1]);
            mask   = true(size(y, 1:3));

            fitting              = [];
            fitting.solver       = 'askadam';
            fitting              = objGPU.check_set_default(fitting);
            fitting.start        = 'likelihood';
            fitting.iteration    = 50;
            extraData            = [];

            out = objGPU.estimate(y, mask, extraData, fitting);

            testCase.verifyTrue(isfield(out, 'final'));
            for name = {'f', 'Da', 'De', 'Rs', 'fs'}
                testCase.verifyTrue(isfield(out.final, name{1}));
                testCase.verifyTrue(all(isfinite(out.final.(name{1})(:))));
            end
        end

        function testLikelihoodStartOrder(testCase)
            % the likelihood start returns Rs, fs, f, Da, De in this order (before 25 Nov 2026 the Da row was dropped
            % instead of p2, so Da and De started at De and p2)
            o = gpuSANDI([0.05, 0.3, 0.8, 1.5, 2.3, 3.5], 6 * ones(1, 6), 13 * ones(1, 6), 3);
            o.updateProperty(gpuSANDI.check_set_default(struct('solver', 'askadam')));
            x = o.traindata(1000, 0); x = reshape(x, size(x, 1), []);
            testCase.verifyEqual(size(x, 1), 5);
            testCase.verifyTrue(all(x(4, :) >= 1.5 & x(4, :) <= 2.2), 'Da row');
            testCase.verifyTrue(all(x(5, :) >= 0.5 & x(5, :) <= 3), 'De row');
        end

        function testClinicalParameterSet(testCase)
            o = gpuSANDI([0.05, 0.3, 0.8, 1.5, 2.3, 3.5], 6 * ones(1, 6), 13 * ones(1, 6), 2);
            o.updateProperty(gpuSANDI.check_set_default(struct('solver', 'askadam', 'model', 'clinical')));
            testCase.verifyEqual(o.modelParams(:).', {'Rs', 'fs', 'f'});
            testCase.verifyEqual(double([o.lb(1) o.ub(1)]), [1 12]);
            testCase.verifyEqual(double(gpuSANDI.clinical_De(0, 0, 3)), 3, 'AbsTol', 1e-6);      % no neurites, no soma: free D
            testCase.verifyEqual(double(gpuSANDI.clinical_De(0.2, 1, 3)), 0, 'AbsTol', 1e-6);    % no extra-cellular space
            x = o.traindata(500, 0); testCase.verifyEqual(size(x, 1), 3);
            testCase.verifyError(@() gpuSANDI.check_set_default(struct('model', 'simple')), 'gpuSANDI:model');
        end

        function testClinicalMCMCRuns(testCase)
            % clinical model with MCMC (MH): the fixed Da must broadcast like the sampled parameters
            gacelletest.assumeGPU(testCase);
            rng(3); gpurng(3);
            b = [0.05, 0.3, 0.8, 1.5, 2.3, 3.5]; N = 6;
            o = gpuSANDI(b, 6 * ones(size(b)), 13 * ones(size(b)), 2);
            o.updateProperty(gpuSANDI.check_set_default(struct('solver', 'askadam', 'model', 'clinical')));
            s = o.FWD(struct('Rs', 6 + rand(1, N), 'fs', 0.3 * ones(1, N), 'f', 0.5 * ones(1, N)), 'wide');
            y = permute(s + randn(size(s)) / 100, [3 2 4 1]);
            f = struct('solver', 'mcmc', 'model', 'clinical', 'algorithm', 'MH', 'iteration', 200, 'burnin', 0.5, 'thinning', 5);
            out = gpuSANDI(b, 6 * ones(size(b)), 13 * ones(size(b)), 2).estimate(y, true(size(y, 1:3)), [], f);
            testCase.verifyTrue(all(isfinite(out.mean.fs(:))) && all(isfinite(out.mean.Rs(:))));
            testCase.verifyTrue(isfield(out.mean, 'De') && isfield(out.mean, 'fneurite'));
        end

        function testClinicalFit(testCase)
            % clinical SANDI phantom (Da 1.85, Ds 2, De tied), askadam: fs and f recovered, derived outputs present
            gacelletest.assumeGPU(testCase);
            rng(2); gpurng(2);
            b = [0.05, 0.3, 0.8, 1.5, 2.3, 3.5, 4.8, 6.0]; N = 30;
            o = gpuSANDI(b, 6 * ones(size(b)), 13 * ones(size(b)), 2);
            o.updateProperty(gpuSANDI.check_set_default(struct('solver', 'askadam', 'model', 'clinical')));
            P = struct('Rs', 5 + 5 * rand(1, N), 'fs', 0.1 + 0.4 * rand(1, N), 'f', 0.2 + 0.6 * rand(1, N));
            s = o.FWD(P, 'wide');
            y = permute(s + randn(size(s)) / 100, [3 2 4 1]); mask = true(size(y, 1:3));
            f = struct('solver', 'askadam', 'model', 'clinical', 'iteration', 2000, 'start', 'likelihood');
            out = gpuSANDI(b, 6 * ones(size(b)), 13 * ones(size(b)), 2).estimate(y, mask, [], f);
            testCase.verifyFalse(isfield(out.final, 'Da') && ~isequal(unique(out.final.Da(:)).', single(1.85)));
            testCase.verifyLessThan(median(abs(out.final.fs(:).' - P.fs)), 0.1, 'fs');
            testCase.verifyLessThan(median(abs(out.final.f(:).' - P.f)), 0.1, 'f');
            testCase.verifyEqual(double(out.final.De(:)), double(gpuSANDI.clinical_De(out.final.fs(:), out.final.f(:), 3)), 'AbsTol', 1e-5);
            testCase.verifyEqual(double(out.final.fneurite(:) + out.final.fs(:) + out.final.fextra(:)), ones(N, 1), 'AbsTol', 1e-5);
        end
    end
end
