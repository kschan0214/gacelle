classdef SmokeFit_NEXITest < matlab.unittest.TestCase
    % Tier-2 smoke test for gpuNEXI: fit a tiny synthetic multi-shell DWI
    % dataset and check the fit runs and produces finite output. Modeled
    % on NEXI/demo_gpuNEXI_NoisePropagation.m, shrunk from 1e3 voxels /
    % 15 b-values down to a handful of each for speed.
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
        function testRicianMeanReducesBias(testCase)
            % spherical means of Rician magnitudes at b = 0 SNR 10: the 'ricianmean' noise model removes most of the
            % noise-floor bias of fa and De; tex = (1 - fa) / ra is returned
            gacelletest.assumeGPU(testCase);
            b = [2.3, 3.5, 4.8, 6.5, 2.3, 3.5, 4.8, 6.5, 11.0]; D = [13 13 13 13 21 21 21 21 21];
            rng(4); gpurng(4); N = 200;
            p = struct('fa', single(0.2 + 0.5*rand(1,N)), 'Da', single(2 + rand(1,N)), 'De', single(0.6 + 0.8*rand(1,N)));
            p.ra = single((1 - double(p.fa)) ./ (5 + 40*rand(1,N)));
            s = double(gather(gpuNEXI(b, D).FWD(p, 0))); sg = 0.1; y = zeros(size(s));
            for k = 1:30; y = y + abs(s + sg*(randn(size(s)) + 1i*randn(size(s)))); end; y = permute(single(y/30), [3 2 4 1]);
            f0 = struct('solver', 'askadam', 'iteration', 3000);
            o0 = gpuNEXI(b, D).estimate(y, true(N,1), [], f0);
            f1 = f0; f1.noiseModel = 'ricianmean';
            rng(5); gpurng(5); o1 = gpuNEXI(b, D).estimate(y, true(N,1), struct('noiseSigma', sg), f1);
            bias = @(o, q) abs(median(double(o.final.(q)(:)).' - double(p.(q))));
            testCase.verifyLessThan(bias(o1, 'fa'), 0.5 * bias(o0, 'fa'), 'fa bias');
            testCase.verifyLessThan(bias(o1, 'De'), 0.5 * bias(o0, 'De'), 'De bias');
            testCase.verifyEqual(double(o1.final.tex(:)), double((1 - o1.final.fa(:)) ./ o1.final.ra(:)), 'RelTol', 1e-5);
            % a noise map [x,y,z] with the same value gives the same fit as the scalar
            rng(5); gpurng(5);
            o2 = gpuNEXI(b, D).estimate(y, true(N,1), struct('noiseSigma', sg*ones(N,1)), f1);
            testCase.verifyEqual(double(o2.final.fa(:)), double(o1.final.fa(:)), 'AbsTol', 1e-3, 'noise map vs scalar');
        end

        function testRicianMeanGuards(testCase)
            b = [2.3, 3.5, 4.8]; D = [13 13 13];
            testCase.verifyError(@() gpuNEXI.check_set_default(struct('noiseModel', 'ricianmean', 'lmax', 2)), 'gpuNEXI:noiseModel');
            testCase.verifyError(@() gpuNEXI.check_set_default(struct('noiseModel', 'foo')), 'gpuNEXI:noiseModel');
            testCase.verifyError(@() gpuNEXI.check_set_default(struct('noiseModel', 'ricianmean', 'solver', 'mcmc', ...
                'mcmcClass', 'mcmc_bayes', 'likelihood', 'gaussian_ricianmean')), 'gpuNEXI:noiseModel');
            gacelletest.assumeGPU(testCase);
            y = 0.5 * ones(4, 1, 1, 3, 'single');
            testCase.verifyError(@() gpuNEXI(b, D).estimate(y, true(4,1), [], struct('noiseModel', 'ricianmean', 'iteration', 5)), 'gpuNEXI:noiseModel');
        end

        function testAskadamFitRunsAndIsFinite(testCase)
            gacelletest.assumeGPU(testCase);

            seed = 1; rng(seed); gpurng(seed);

            Nsample       = 8;
            bval_sorted   = [2.3, 3.5, 4.8, 6.5, 2.3, 3.5];   % ms/um^2
            BDELTA_sorted = [13, 13, 13, 13, 21, 21];         % ms

            pars.fa = 0.1 + 0.7 * rand(1, Nsample);
            pars.Da = 1.5 + 1.5 * rand(1, Nsample);
            pars.De = 0.5 + 1.0 * rand(1, Nsample);
            tex     = 2   + 48  * rand(1, Nsample);
            pars.ra = (1 - pars.fa) ./ tex;
            pars.p2 = 0.05 + 0.45 * rand(1, Nsample);

            lmax   = 2;
            objGPU = gpuNEXI(bval_sorted, BDELTA_sorted);
            s      = objGPU.FWD(pars, lmax);
            noise  = 1 / 50;
            y      = s + noise * randn(size(s));
            y      = permute(y, [3 2 4 1]);
            mask   = true(size(y, 1:3));

            fitting              = [];
            fitting.solver       = 'askadam';
            fitting              = objGPU.check_set_default(fitting);
            fitting.lmax         = lmax;
            fitting.start        = 'likelihood';
            fitting.iteration    = 50;
            extraData            = [];

            out = objGPU.estimate(y, mask, extraData, fitting);

            testCase.verifyTrue(isfield(out, 'final'));
            for name = {'fa', 'Da', 'De', 'ra', 'p2'}
                testCase.verifyTrue(isfield(out.final, name{1}));
                testCase.verifyTrue(all(isfinite(out.final.(name{1})(:))));
            end
        end
    end
end
