classdef SmokeFit_ESANDIXTest < matlab.unittest.TestCase
    % Tier-2 smoke tests for gpuESANDIX: tiny synthetic two-diffusion-time data; askadam (lmax 0, 2), MCMC (MH, ensemble),
    % the exact limit fimp = 0 (= gpuSANDIX), the Rician-mean noise model and the input guards.
    %
    % Kwok-Shing Chan @ MGH

    methods (TestClassSetup)
        function addGacellePath(testCase) %#ok<MANU>
            projectRoot = fileparts(fileparts(mfilename('fullpath')));
            addpath(projectRoot); addpath_gacelle(projectRoot);
        end
    end

    methods (Test)
        function testAskadamFitRunsAndIsFinite(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, D] = SmokeFit_ESANDIXTest.data(2);
            for lmax = [0 2]
                yl = y(:,:,:,1:numel(gpuESANDIX(b, 6, D).b)*(lmax/2+1));
                out = SmokeFit_ESANDIXTest.obj(b, D).estimate(yl, mask, [], struct('solver','askadam','iteration',50,'lmax',lmax));
                SmokeFit_ESANDIXTest.verifyMaps(testCase, out.final, lmax);
                testCase.verifyEqual(double(out.final.tex(:)), double((1 - out.final.fa(:)) ./ out.final.ra(:)), 'RelTol', 1e-4);
            end
        end

        function testMcmcFitRunsAndIsFinite(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, D] = SmokeFit_ESANDIXTest.data(0);
            f = struct('solver','mcmc','algorithm','MH','iteration',100,'burnin',0.5,'thinning',5,'metric',{{'mean','std'}});
            out = SmokeFit_ESANDIXTest.obj(b, D).estimate(y, mask, [], f);
            SmokeFit_ESANDIXTest.verifyMaps(testCase, out.mean, 0);
            f = struct('solver','mcmc','algorithm','ensemble','Nwalker',8,'StepSize',2,'iteration',50,'burnin',0.5,'thinning',5,'metric',{{'mean'}});
            out = SmokeFit_ESANDIXTest.obj(b, D).estimate(y, mask, [], f);
            SmokeFit_ESANDIXTest.verifyMaps(testCase, out.mean, 0);
        end

        function testLimitMatchesReference(testCase)
            % fimp = 0: the signal is gpuSANDIX's, for both solver paths and lmax 0, 2
            gacelletest.assumeGPU(testCase);
            b = [0 1 2.5 4 6 0 1 2.5 4 6 10]; D = [13 13 13 13 13 30 30 30 30 30 30];
            p = SmokeFit_ESANDIXTest.pars(20); p.fimp = 0 * p.fimp; q = structfun(@(v) gpuArray(single(v)), p, 'UniformOutput', false);
            for lmax = [0 2]
                for sv = {[], 'mcmc'}
                    a = gather(SmokeFit_ESANDIXTest.obj(b, D).FWD(q, lmax, sv{1})); c = gather(gpuSANDIX(b, 6, D).FWD(q, lmax, sv{1}));
                    testCase.verifyLessThan(max(abs(a(:) - c(:))), 1e-6);
                end
            end
        end

        function testRicianMeanAndGuards(testCase)
            [y, mask, b, D] = SmokeFit_ESANDIXTest.data(0);
            cls = class(SmokeFit_ESANDIXTest.obj(b, D));
            testCase.verifyError(@() feval([cls '.check_set_default'], struct('noiseModel','ricianmean','lmax',2)), [cls ':noiseModel']);
            testCase.verifyError(@() feval([cls '.check_set_default'], struct('noiseModel','foo')), [cls ':noiseModel']);
            testCase.verifyError(@() SmokeFit_ESANDIXTest.obj(b*1000, D), [cls ':bval']);
            gacelletest.assumeGPU(testCase);
            testCase.verifyError(@() SmokeFit_ESANDIXTest.obj(b, D).estimate(y, mask, [], struct('noiseModel','ricianmean','iteration',5)), [cls ':noiseModel']);
            out = SmokeFit_ESANDIXTest.obj(b, D).estimate(y, mask, struct('noiseSigma', 0.02), struct('noiseModel','ricianmean','iteration',50));
            SmokeFit_ESANDIXTest.verifyMaps(testCase, out.final, 0);
        end
    end

    methods (Static)
        function o = obj(b, D)
            o = gpuESANDIX(b, 6, D);
        end

        function p = pars(n)
            rng(2); p = struct('Rs', 4 + 6*rand(1,n), 'fs', 0.05 + 0.3*rand(1,n), 'fimp', 0.15*rand(1,n), 'fa', 0.2 + 0.6*rand(1,n), ...
                'Da', 1.5 + 1.5*rand(1,n), 'De', 0.5 + rand(1,n), 'p2', 0.1 + 0.6*rand(1,n));
            p.ra = (1 - p.fa) ./ (5 + 40*rand(1,n));
        end

        function [y, mask, b, D] = data(lmax)
            seed = 1; rng(seed); gpurng(seed);
            b = [0 1 2.5 4 6 0 1 2.5 4 6 10]; D = [13 13 13 13 13 30 30 30 30 30 30]; n = 12;
            s = SmokeFit_ESANDIXTest.obj(b, D).FWD(SmokeFit_ESANDIXTest.pars(n), max(lmax, 2));
            s = s + randn(size(s)) / 100;
            y = single(permute(s, [3 2 4 1]));             % [1, n, 1, Nmeas]
            if lmax == 0; y = y(:,:,:,1:size(s,1)/2); end
            mask = true(1, n);
        end

        function verifyMaps(testCase, M, lmax)
            fn = {'Rs','fs','fimp','fa','Da','De','ra','tex'}; if lmax == 2; fn{end+1} = 'p2'; end
            for k = 1:numel(fn)
                testCase.verifyTrue(isfield(M, fn{k}), fn{k});
                testCase.verifyTrue(all(isfinite(M.(fn{k})(:))), fn{k});
            end
        end
    end
end
