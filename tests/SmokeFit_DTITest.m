classdef SmokeFit_DTITest < matlab.unittest.TestCase
    % Smoke tests for gpuDTI.
    %   Tier 2 (GPU): fit a tiny synthetic tensor dataset with askadam and mcmc (MH and ensemble), in both
    %   parametrisations, and check finite output inside the bounds and MD / FA close to the truth (askadam);
    %   real-valued data with negative values fit.
    %   No GPU: constructor guards, the two parametrisations give the same forward signal, tensor_metrics on a known
    %   tensor.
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
            [y, mask, b, g, T] = SmokeFit_DTITest.data(100);
            out = gpuDTI(b, g).estimate(y, mask, [], struct('solver','askadam','iteration',400));
            SmokeFit_DTITest.verifyMaps(testCase, out, 'final', mask, 'elements');
            testCase.verifyLessThan(max(abs(out.final.derived.MD(:) ./ T.MD(:) - 1)), 0.05, 'MD');
            testCase.verifyLessThan(max(abs(out.final.derived.FA(:) - T.FA(:))), 0.05, 'FA');
            S0 = out.final.S0;                                          % data units
            testCase.verifyLessThan(max(abs(S0(:) ./ T.S0(:) - 1)), 0.05, 'S0');
        end

        function testAskadamMDdeviatoric(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g, T] = SmokeFit_DTITest.data(100);
            out = gpuDTI(b, g).estimate(y, mask, [], struct('solver','askadam','iteration',400,'tensorParam','MDdeviatoric'));
            SmokeFit_DTITest.verifyMaps(testCase, out, 'final', mask, 'MDdeviatoric');
            testCase.verifyLessThan(max(abs(out.final.MD(:) ./ T.MD(:) - 1)), 0.05, 'MD');
            testCase.verifyLessThan(max(abs(out.final.derived.FA(:) - T.FA(:))), 0.05, 'FA');
        end

        function testMcmcFitRunsAndIsFinite(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g] = SmokeFit_DTITest.data(50);
            f   = struct('solver','mcmc','algorithm','MH','iteration',200,'burnin',0.5,'thinning',5,'metric',{{'mean','std'}});
            out = gpuDTI(b, g).estimate(y, mask, [], f);
            SmokeFit_DTITest.verifyMaps(testCase, out, 'mean', mask, 'elements');
            testCase.verifyFalse(isfield(out, 'derived'));
            f.tensorParam = 'MDdeviatoric';
            out = gpuDTI(b, g).estimate(y, mask, [], f);
            SmokeFit_DTITest.verifyMaps(testCase, out, 'mean', mask, 'MDdeviatoric');
            f   = struct('solver','mcmc','algorithm','ensemble','Nwalker',16,'StepSize',2,'iteration',100, ...
                         'burnin',0.5,'thinning',5,'metric',{{'mean','std'}});
            out = gpuDTI(b, g).estimate(y, mask, [], f);
            SmokeFit_DTITest.verifyMaps(testCase, out, 'mean', mask, 'elements');
        end

        function testSignedRealData(testCase)
            % real-valued data with negative values (low SNR): the signal-domain fit runs and stays finite
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g] = SmokeFit_DTITest.data(4);
            testCase.assumeTrue(any(y(:) < 0), 'no negative values in the test data');
            out = gpuDTI(b, g).estimate(y, mask, [], struct('solver','askadam','iteration',200));
            SmokeFit_DTITest.verifyMaps(testCase, out, 'final', mask, 'elements');
        end

        function testGuards(testCase)
            [~, ~, b, g] = SmokeFit_DTITest.data(50);
            testCase.verifyError(@() gpuDTI(b * 1000, g), 'gpuDTI:bval');                    % s/mm2
            testCase.verifyError(@() gpuDTI(b, g(:, 1:end-1)), 'gpuDTI:bvec');               % size
            gz = g; gz(:, end) = 0;
            testCase.verifyError(@() gpuDTI(b, gz), 'gpuDTI:bvec');                          % b > 0 without direction
            b5 = [0 1 1 1 1 1]; g5 = [zeros(3,1), [1 0 0; 0 1 0; 0 0 1; 1 1 0; 1 0 1].'];
            testCase.verifyError(@() gpuDTI(b5, g5), 'gpuDTI:design');                       % 5 directions
            o  = gpuDTI(b, g);
            testCase.verifyError(@() o.check_set_default(struct('tensorParam','cholesky')), 'gpuDTI:tensorParam');
        end

        function testParametrisationsSameSignal(testCase)
            [~, ~, b, g] = SmokeFit_DTITest.data(50);
            o  = gpuDTI(b, g);
            p  = struct('S0', [1 0.9], 'Dxx', [1.2 0.5], 'Dyy', [0.4 0.6], 'Dzz', [0.5 0.7], 'Dxy', [0.1 -0.05], ...
                        'Dxz', [0 0.02], 'Dyz', [-0.1 0]);
            MD = (p.Dxx + p.Dyy + p.Dzz) / 3;
            q  = struct('S0', p.S0, 'MD', MD, 'dDxx', p.Dxx - MD, 'dDyy', p.Dyy - MD, 'Dxy', p.Dxy, 'Dxz', p.Dxz, 'Dyz', p.Dyz);
            s1 = o.FWD(p); s2 = o.FWD(q);
            testCase.verifyEqual(size(s1), [numel(b) 2]);
            testCase.verifyLessThan(max(abs(s1(:) - s2(:))), 1e-6);
            % ensemble layout [1,Nv,Nw] -> [Nb,Nv,Nw]
            pw = structfun(@(a) repmat(a, 1, 1, 3), p, 'UniformOutput', false);
            testCase.verifyEqual(size(o.FWD(pw)), [numel(b) 2 3]);
        end

        function testFreeWater(testCase)
            % fitting.freeWater: false leaves the fit bitwise unchanged; on a two-shell phantom with fw 0-0.6 the free-water
            % fraction and the tissue MD / FA are recovered (a plain DTI fit is biased by the water); one shell errors
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g, T] = SmokeFit_DTITest.dataFreeWater(50);
            f  = struct('solver', 'askadam', 'lossFunction', 'L2', 'iteration', 3000);
            rng(3); parallel.gpu.rng(3); o0 = gpuDTI(b, g).estimate(y, mask, [], f);
            f0 = f; f0.freeWater = false;
            rng(3); parallel.gpu.rng(3); o1 = gpuDTI(b, g).estimate(y, mask, [], f0);
            for p = {'S0', 'Dxx', 'Dyy', 'Dzz', 'Dxy', 'Dxz', 'Dyz'}; testCase.verifyEqual(gather(o1.final.(p{1})), gather(o0.final.(p{1})), p{1}); end
            fw = f; fw.freeWater = true;
            rng(3); parallel.gpu.rng(3); o2 = gpuDTI(b, g).estimate(y, mask, [], fw);
            e = double(o2.final.fw(:)) - T.fw(:);
            testCase.verifyLessThan(sqrt(mean(e.^2)), 0.05, 'fw RMSE');
            md2 = double(o2.final.derived.MD(:)); md0 = double(o0.final.derived.MD(:)); fa2 = double(o2.final.derived.FA(:));
            testCase.verifyLessThan(median(abs(md2 ./ T.MD(:) - 1)), 0.1, 'tissue MD');
            testCase.verifyLessThan(median(abs(fa2 - T.FA(:))), 0.05, 'tissue FA');
            testCase.verifyGreaterThan(median(md0 ./ T.MD(:)), 1.2, 'plain DTI MD biased by the water');
            % one b > 0 shell: error
            one = b == 0 | abs(b - 1) < 0.05;
            testCase.verifyError(@() gpuDTI(b(one), g(:, one)).estimate(y(:,:,:,one), mask, [], fw), 'gpuDTI:freeWaterShells');
        end

        function testTensorMetrics(testCase)
            R  = SmokeFit_DTITest.rotation(0.3, 0.7, 1.1);
            D  = R * diag([1.7 0.4 0.3]) * R.';
            e  = struct('Dxx', D(1,1), 'Dyy', D(2,2), 'Dzz', D(3,3), 'Dxy', D(1,2), 'Dxz', D(1,3), 'Dyz', D(2,3));
            T  = gpuDTI.tensor_metrics(e);
            ev = [1.7 0.4 0.3]; md = mean(ev);
            testCase.verifyEqual(double(T.MD), md, 'AbsTol', 1e-5);
            testCase.verifyEqual(double(T.FA), sqrt(1.5*sum((ev-md).^2)/sum(ev.^2)), 'AbsTol', 1e-5);
            testCase.verifyEqual(double(T.AD), 1.7, 'AbsTol', 1e-5);
            testCase.verifyEqual(double(T.RD), 0.35, 'AbsTol', 1e-5);
            testCase.verifyEqual(abs(double(squeeze(T.V1)).' * R(:,1)), 1, 'AbsTol', 1e-5);
            testCase.verifyEqual(abs(double(squeeze(T.V2)).' * R(:,2)), 1, 'AbsTol', 1e-5);
            testCase.verifyEqual(abs(double(squeeze(T.V3)).' * R(:,3)), 1, 'AbsTol', 1e-5);
            testCase.verifyFalse(T.nonPSD);
        end
    end

    methods (Static)
        function [y, mask, b, g, T] = data(snr)
            % 3x3 voxels of rotated tensors (FA 0.2-0.8), b = 0 (x4) + 30 directions at b = 1 and 2 ms/um2;
            % real Gaussian noise, SNR at b = 0 = snr
            seed = 1; rng(seed);
            sz   = [3 3 1]; Nv = prod(sz);
            dirs = randn(3, 30); dirs = dirs ./ vecnorm(dirs);
            b    = [zeros(1,4), ones(1,30), 2*ones(1,30)];
            g    = [zeros(3,4), dirs, dirs];
            T.S0 = reshape(500 * (0.8 + 0.4*rand(1,Nv)), sz);
            Dv   = zeros(3,3,Nv);
            for k = 1:Nv
                l1 = 1.0 + 0.8*rand; l2 = 0.25 + 0.5*rand; l3 = 0.2 + 0.4*rand;
                R  = SmokeFit_DTITest.rotation(2*pi*rand, pi*rand, 2*pi*rand);
                Dv(:,:,k) = R * diag([l1 l2 l3]) * R.';
            end
            e    = @(i,j) reshape(Dv(i,j,:), sz);
            Tm   = gpuDTI.tensor_metrics(struct('Dxx',e(1,1),'Dyy',e(2,2),'Dzz',e(3,3),'Dxy',e(1,2),'Dxz',e(1,3),'Dyz',e(2,3)));
            T.MD = double(Tm.MD); T.FA = double(Tm.FA);
            q    = zeros([sz numel(b)]);
            for n = 1:numel(b)
                gn = g(:,n); qn = zeros(1,Nv);
                for k = 1:Nv; qn(k) = gn.' * Dv(:,:,k) * gn; end
                q(:,:,:,n) = reshape(qn, sz);
            end
            y    = T.S0 .* exp(-reshape(b,1,1,1,[]) .* q);
            y    = y + (T.S0 / snr) .* randn(size(y));
            mask = true(sz);
        end

        function [y, mask, b, g, T] = dataFreeWater(snr)
            % 8x8 voxels: tissue tensors (MD 0.6-0.9, FA 0.2-0.8, random orientation) plus free water (Diso 3.0) with
            % fw 0-0.6; b = 0 (x6) + 30 directions at b = 0.5 and at b = 1 ms/um2; real Gaussian noise, SNR at b = 0 = snr
            rng(5);
            sz = [8 8 1]; Nv = prod(sz);
            dirs = randn(3, 30); dirs = dirs ./ vecnorm(dirs);
            b    = [zeros(1,6), 0.5*ones(1,30), ones(1,30)];
            g    = [zeros(3,6), dirs, dirs];
            md   = 0.6 + 0.3*rand(1,Nv); fa = 0.2 + 0.6*rand(1,Nv); fw = 0.6*rand(1,Nv);
            r    = (1 + sqrt(1 - (1 - fa.^2) .* (1 - 2*fa.^2))) ./ (1 - fa.^2);      % l1 / l2 of (l1, l2, l2)
            l2   = 3 * md ./ (r + 2); l1 = r .* l2;
            P    = struct('S0', ones(1,Nv), 'fw', fw);
            for k = 1:Nv
                R = SmokeFit_DTITest.rotation(2*pi*rand, pi*rand, 2*pi*rand); D = R * diag([l1(k) l2(k) l2(k)]) * R.';
                P.Dxx(k) = D(1,1); P.Dyy(k) = D(2,2); P.Dzz(k) = D(3,3); P.Dxy(k) = D(1,2); P.Dxz(k) = D(1,3); P.Dyz(k) = D(2,3);
            end
            o    = gpuDTI(b, g); o = o.updateProperty(struct('solver', 'askadam', 'freeWater', true, 'Diso', 3.0));
            s    = o.FWD(P);                                                         % [Nb, Nv]
            y    = 500 * reshape(double(s).', [sz numel(b)]);
            y    = y + (500 / snr) * randn(size(y));
            mask = true(sz);
            T    = struct('fw', reshape(fw, sz), 'MD', reshape(md, sz), 'FA', reshape(fa, sz));
        end

        function R = rotation(a, bt, c)
            Rz = @(t) [cos(t) -sin(t) 0; sin(t) cos(t) 0; 0 0 1];
            Ry = @(t) [cos(t) 0 sin(t); 0 1 0; -sin(t) 0 cos(t)];
            R  = Rz(a) * Ry(bt) * Rz(c);
        end

        function verifyMaps(testCase, out, metric, mask, tensorParam)
            C  = gpuDTI.contract(tensorParam);
            for k = 1:numel(C.modelParams) - 1          % noise is not checked
                p = C.modelParams{k};
                x = out.(metric).(p);
                if strcmp(p, 'S0') && isfield(out, 'S0Units'); x = x ./ max(out.signalScale, eps('single')); end   % bounds are relative
                testCase.verifyEqual(size(x, 1:3), size(mask, 1:3), p);
                testCase.verifyTrue(all(isfinite(x(:))), p);
                testCase.verifyTrue(all(x(mask) >= C.lb(k) & x(mask) <= C.ub(k)), p);
            end
            dv = out.(metric).derived;
            testCase.verifyTrue(all(isfinite(dv.MD(:))) && all(isfinite(dv.FA(:))), 'derived');
            testCase.verifyEqual(size(dv.V1), [size(mask, 1:3) 3]);
        end
    end
end
