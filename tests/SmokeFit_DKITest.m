classdef SmokeFit_DKITest < matlab.unittest.TestCase
    % Smoke tests for gpuDKI.
    %   Tier 2 (GPU): fit a tiny synthetic DKI dataset with askadam (with and without TV on the kurtosis elements) and
    %   mcmc (MH and ensemble); check finite output inside the bounds and MD / MK close to the truth (askadam).
    %   No GPU: constructor guards, forward model (W = 0 equals gpuDTI; the two parametrisations agree), kurtosis
    %   metrics of an isotropic tensor.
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
        function testAskadamFitRunsAndIsAccurate(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g, T] = SmokeFit_DKITest.data(200);
            out = gpuDKI(b, g).estimate(y, mask, [], struct('solver','askadam'));
            SmokeFit_DKITest.verifyMaps(testCase, out, 'final', mask, 'elements');
            testCase.verifyLessThan(max(abs(out.final.derived.MD(:) ./ T.MD(:) - 1)), 0.05, 'MD');
            testCase.verifyLessThan(max(abs(out.final.derived.MK(:) - T.MK(:))), 0.15, 'MK');
        end

        function testAskadamTVOnKurtosis(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g] = SmokeFit_DKITest.data(50);
            o = gpuDKI(b, g);
            f = o.check_set_default(struct('solver','askadam','lambda',1e-3,'regmap','W','iteration',300));
            testCase.verifyEqual(numel(f.regmap), 15);
            testCase.verifyEqual(numel(f.lambda), 15);
            out = o.estimate(y, mask, [], struct('solver','askadam','lambda',1e-3,'regmap','W','iteration',300));
            SmokeFit_DKITest.verifyMaps(testCase, out, 'final', mask, 'elements');
        end

        function testMcmcFitRunsAndIsFinite(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g] = SmokeFit_DKITest.data(50);
            f   = struct('solver','mcmc','algorithm','MH','iteration',200,'burnin',0.5,'thinning',5,'metric',{{'mean','std'}});
            out = gpuDKI(b, g).estimate(y, mask, [], f);
            SmokeFit_DKITest.verifyMaps(testCase, out, 'mean', mask, 'elements');
            f.tensorParam = 'MDdeviatoric';
            out = gpuDKI(b, g).estimate(y, mask, [], f);
            SmokeFit_DKITest.verifyMaps(testCase, out, 'mean', mask, 'MDdeviatoric');
            f   = struct('solver','mcmc','algorithm','ensemble','Nwalker',48,'StepSize',2,'iteration',100, ...
                         'burnin',0.5,'thinning',5,'metric',{{'mean','std'}});
            out = gpuDKI(b, g).estimate(y, mask, [], f);
            SmokeFit_DKITest.verifyMaps(testCase, out, 'mean', mask, 'elements');
        end

        function testGuards(testCase)
            [~, ~, b, g] = SmokeFit_DKITest.data(50);
            testCase.verifyError(@() gpuDKI(b * 1000, g), 'gpuDKI:bval');                    % s/mm2
            testCase.verifyError(@() gpuDKI(b, g(:, 1:end-1)), 'gpuDKI:bvec');               % size
            one = b <= 1;                                                                    % b = 0 and one shell
            testCase.verifyError(@() gpuDKI(b(one), g(:, one)), 'gpuDKI:design');
            o = gpuDKI(b, g);
            testCase.verifyError(@() o.check_set_default(struct('tensorParam','cholesky')), 'gpuDKI:tensorParam');
        end

        function testForwardModel(testCase)
            [~, ~, b, g] = SmokeFit_DKITest.data(50);
            o  = gpuDKI(b, g); od = gpuDTI(b, g);
            p  = struct('S0', [1 0.9], 'Dxx', [1.2 0.5], 'Dyy', [0.4 0.6], 'Dzz', [0.5 0.7], 'Dxy', [0.1 -0.05], ...
                        'Dxz', [0 0.02], 'Dyz', [-0.1 0]);
            p0 = p; for k = 1:15; p0.(gpuDKI.Wnames{k}) = [0 0]; end
            testCase.verifyLessThan(max(abs(o.FWD(p0) - od.FWD(p)), [], 'all'), 1e-6);   % W = 0: DTI
            pW = p0; pW.W1111 = [1 0.8]; pW.W1122 = [0.3 0.2]; pW.W1123 = [0.05 -0.02];
            MD = (p.Dxx + p.Dyy + p.Dzz) / 3;
            q  = rmfield(pW, {'Dxx','Dyy','Dzz'}); q.MD = MD; q.dDxx = p.Dxx - MD; q.dDyy = p.Dyy - MD;
            testCase.verifyLessThan(max(abs(o.FWD(pW) - o.FWD(q)), [], 'all'), 1e-6);    % parametrisations agree
            pw = structfun(@(a) repmat(a, 1, 1, 3), pW, 'UniformOutput', false);
            testCase.verifyEqual(size(o.FWD(pw)), [numel(b) 2 3]);                       % ensemble layout
        end

        function testKurtosisMetricsIsotropic(testCase)
            % isotropic D (MD 1) and isotropic W with kurtosis K0: Kapp = K0 in every direction
            K0 = 0.9;
            e  = struct('Dxx', 1, 'Dyy', 1, 'Dzz', 1, 'Dxy', 0, 'Dxz', 0, 'Dyz', 0);
            for k = 1:15; e.(gpuDKI.Wnames{k}) = 0; end
            e.W1111 = K0; e.W2222 = K0; e.W3333 = K0; e.W1122 = K0/3; e.W1133 = K0/3; e.W2233 = K0/3;
            T  = gpuDKI.kurtosis_metrics(e);
            testCase.verifyEqual(double(T.MK), K0, 'AbsTol', 1e-5);
            testCase.verifyEqual(double(T.AK), K0, 'AbsTol', 1e-5);
            testCase.verifyEqual(double(T.RK), K0, 'AbsTol', 1e-5);
            testCase.verifyEqual(double(T.MD), 1, 'AbsTol', 1e-6);
        end
    end

    methods (Static)
        function [y, mask, b, g, T] = data(snr)
            % 3x3 voxels: rotated diffusion tensors (as SmokeFit_DTITest) and isotropic kurtosis tensors K0 0.6-1.2;
            % b = 0 (x4) + 30 directions at b = 1, 2, 3 ms/um2; real Gaussian noise, SNR at b = 0 = snr
            seed = 1; rng(seed);
            sz   = [3 3 1]; Nv = prod(sz);
            dirs = randn(3, 30); dirs = dirs ./ vecnorm(dirs);
            b    = [zeros(1,4), ones(1,30), 2*ones(1,30), 3*ones(1,30)];
            g    = [zeros(3,4), dirs, dirs, dirs];
            T.S0 = reshape(500 * (0.8 + 0.4*rand(1,Nv)), sz);
            P    = struct();
            for k = 1:Nv
                l1 = 1.0 + 0.8*rand; l2 = 0.3 + 0.4*rand; l3 = 0.25 + 0.3*rand;
                R  = SmokeFit_DTITest.rotation(2*pi*rand, pi*rand, 2*pi*rand);
                D  = R * diag([l1 l2 l3]) * R.';
                K0 = 0.6 + 0.6*rand;
                P.S0(k) = 1; P.Dxx(k) = D(1,1); P.Dyy(k) = D(2,2); P.Dzz(k) = D(3,3); P.Dxy(k) = D(1,2); P.Dxz(k) = D(1,3); P.Dyz(k) = D(2,3);
                for kw = 1:15; P.(gpuDKI.Wnames{kw})(k) = 0; end
                P.W1111(k) = K0; P.W2222(k) = K0; P.W3333(k) = K0; P.W1122(k) = K0/3; P.W1133(k) = K0/3; P.W2233(k) = K0/3;
            end
            s    = gpuDKI(b, g).FWD(P);                               % [Nb, Nv]
            y    = reshape(s.', [sz numel(b)]) .* T.S0;
            y    = y + (T.S0 / snr) .* randn(size(y));
            Tm   = gpuDKI.kurtosis_metrics(structfun(@(a) reshape(a, sz), P, 'UniformOutput', false));
            T.MD = double(Tm.MD); T.MK = double(Tm.MK);
            mask = true(sz);
        end

        function verifyMaps(testCase, out, metric, mask, tensorParam)
            C  = gpuDKI.contract(tensorParam);
            for k = 1:numel(C.modelParams) - 1
                p = C.modelParams{k};
                x = out.(metric).(p);
                testCase.verifyEqual(size(x, 1:3), size(mask, 1:3), p);
                testCase.verifyTrue(all(isfinite(x(:))), p);
                testCase.verifyTrue(all(x(mask) >= C.lb(k) & x(mask) <= C.ub(k)), p);
            end
            dv = out.(metric).derived;
            testCase.verifyTrue(all(isfinite(dv.MD(:))) && all(isfinite(dv.MK(:))), 'derived');
            testCase.verifyEqual(size(dv.V1), [size(mask, 1:3) 3]);
        end
    end
end
