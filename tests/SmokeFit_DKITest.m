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

        function testConstraint(testCase)
            % fitting.constraint: lambda = 0 leaves the fit bitwise unchanged; on noisy white-matter-like voxels (where an
            % unconstrained fit gives negative apparent kurtosis perpendicular to the fibre) lambda = 1 reduces it without
            % distorting the diffusion tensor
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g] = SmokeFit_DKITest.dataAnisotropic(15);
            f  = struct('solver', 'askadam', 'lossFunction', 'L2', 'iteration', 5000);
            rng(3); parallel.gpu.rng(3); o0 = gpuDKI(b, g).estimate(y, mask, [], f);
            f0 = f; f0.constraint = struct('lambda', 0);
            rng(3); parallel.gpu.rng(3); o1 = gpuDKI(b, g).estimate(y, mask, [], f0);
            pn = gpuDKI.contract('elements').modelParams(1:end-1);
            for k = 1:numel(pn); testCase.verifyEqual(gather(o1.final.(pn{k})), gather(o0.final.(pn{k})), pn{k}); end
            fc = f; fc.constraint = struct('lambda', 1);
            o2 = gpuDKI(b, g).estimate(y, mask, [], fc);
            % violations over 200 directions: Kapp < 0 <=> W(n) < 0 (MD^2 > 0), and Dapp < 0
            [w0, d0] = SmokeFit_DKITest.minWD(o0.final); [w2, d2] = SmokeFit_DKITest.minWD(o2.final);
            testCase.assumeTrue(mean(w0 < -0.02) > 0, 'the unconstrained fit has no negative apparent kurtosis in this draw');
            testCase.verifyLessThan(mean(w2 < -0.02), mean(w0 < -0.02));          % fewer voxels with negative kurtosis
            testCase.verifyGreaterThanOrEqual(mean(d2 >= 0), mean(d0 >= 0));
            % tensor not distorted: the smallest eigenvalue is no further from the truth (stick/zeppelin mixture: 0.275)
            % than in the unconstrained fit (+ 0.02)
            L0 = o0.final.derived.L; L2 = o2.final.derived.L; l3 = 0.5*0.05 + 0.5*0.5;
            testCase.verifyLessThanOrEqual(abs(median(double(L2(:,:,:,3)), 'all') - l3), abs(median(double(L0(:,:,:,3)), 'all') - l3) + 0.02);
        end

        function testNormalisedTV(testCase)
            % fitting.TVnormalise: with lambda = 0 the fit is bitwise unchanged; on a two-region phantom (constant,
            % physically consistent tensors per region) TV on the kurtosis elements with a normalised lambda lowers the
            % within-region spread of MK. The median is not checked: the element-wise (L1, non-smooth) TV does not converge
            % to a start-independent solution with Adam and biased the low-MK region on this tissue (+5 to +23 %); the
            % accuracy check is in testJointTV (development/dki_jtv/diagnostics)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g, reg] = SmokeFit_DKITest.dataTwoRegions(50);
            f  = struct('solver', 'askadam', 'lossFunction', 'L2', 'iteration', 2000);
            rng(3); parallel.gpu.rng(3); o0 = gpuDKI(b, g).estimate(y, mask, [], f);
            f0 = f; f0.TVnormalise = true; f0.lambda = 0; f0.regmap = 'W';
            rng(3); parallel.gpu.rng(3); o1 = gpuDKI(b, g).estimate(y, mask, [], f0);
            pn = gpuDKI.contract('elements').modelParams(1:end-1);
            for k = 1:numel(pn); testCase.verifyEqual(gather(o1.final.(pn{k})), gather(o0.final.(pn{k})), pn{k}); end
            testCase.verifyFalse(isfield(o1, 'TVscale'));
            fj = f; fj.TVnormalise = true; fj.lambda = 0.1; fj.regmap = 'W'; fj.TVmode = '3D'; fj.voxelSize = [2 2 2];
            rng(3); parallel.gpu.rng(3); o2 = gpuDKI(b, g).estimate(y, mask, [], fj);
            testCase.verifyGreaterThan(o2.TVscale, 0);
            for k = 1:numel(pn); testCase.verifyTrue(all(isfinite(o2.final.(pn{k})(:))), pn{k}); end
            for r = 1:2
                m0 = double(o0.final.derived.MK(reg == r)); m2 = double(o2.final.derived.MK(reg == r));
                testCase.verifyLessThan(iqr(m2), 0.7 * iqr(m0), sprintf('region %d: spread of MK', r));
            end
        end

        function testJointTV(testCase)
            % fitting.TVtype = 'joint' (normalised lambda): at SNR 20 on the two-region phantom it lowers the spread of MK
            % without moving its median further from the truth than the voxel-wise fit (+ 10 % of the truth), where the
            % element-wise TV raises the low-MK region's median by about 20 %; guards on regmap and lambda
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g, reg, mkT] = SmokeFit_DKITest.dataTwoRegions(20);
            f  = struct('solver', 'askadam', 'lossFunction', 'L2', 'iteration', 2000);
            rng(3); parallel.gpu.rng(3); o0 = gpuDKI(b, g).estimate(y, mask, [], f);
            fj = f; fj.TVnormalise = true; fj.TVtype = 'joint'; fj.lambda = 0.3; fj.regmap = 'W'; fj.TVmode = '3D'; fj.voxelSize = [2 2 2];
            rng(3); parallel.gpu.rng(3); o2 = gpuDKI(b, g).estimate(y, mask, [], fj);
            testCase.verifyGreaterThan(o2.TVscale, 0);
            for r = 1:2
                m0 = double(o0.final.derived.MK(reg == r)); m2 = double(o2.final.derived.MK(reg == r));
                testCase.verifyLessThan(iqr(m2), 0.7 * iqr(m0), sprintf('region %d: spread of MK', r));
                testCase.verifyLessThanOrEqual(abs(median(m2) - mkT(r)), abs(median(m0) - mkT(r)) + 0.1 * mkT(r), sprintf('region %d: median MK', r));
            end
            testCase.verifyError(@() gpuDKI.check_set_default(struct('solver', 'askadam', 'TVtype', 'joint', 'lambda', 0.1, 'regmap', {{'S0'}})), 'gpuDKI:TVtypeRegmap');
            testCase.verifyError(@() gpuDKI.check_set_default(struct('solver', 'askadam', 'TVtype', 'tensor')), 'gpuDKI:TVtype');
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

        function testKurtosisMetricsAnisotropic(testCase)
            % Gaussian mixture (rotated stick-like tensor + isotropic compartment): its cumulant expansion gives exact
            % D = <D_i> and MD^2 W(n) = 3 Var_i(n'D_i n), i.e. W_ijkl = (3/MD^2) sym(<D_ij D_kl> - <D_ij><D_kl>).
            % kurtosis_metrics (256 Fibonacci directions for MK, V1 for AK, 20 perpendicular directions for RK) is
            % compared with Kapp computed directly from the compartments on dense direction sets.
            R  = SmokeFit_DTITest.rotation(0.7, 1.1, 2.3);
            Dc = {R * diag([2.0 0.15 0.15]) * R.', 0.9 * eye(3)};  f = [0.6 0.4];
            Dm = f(1) * Dc{1} + f(2) * Dc{2};  MD = trace(Dm) / 3;
            T4 = zeros(3,3,3,3);
            for i = 1:3; for j = 1:3; for k = 1:3; for l = 1:3
                T4(i,j,k,l) = f(1)*Dc{1}(i,j)*Dc{1}(k,l) + f(2)*Dc{2}(i,j)*Dc{2}(k,l) - Dm(i,j)*Dm(k,l);
            end; end; end; end
            Ws = (T4 + permute(T4, [1 3 2 4]) + permute(T4, [1 4 3 2])) / 3;       % fully symmetric part
            W  = 3 / MD^2 * Ws;
            e  = struct('Dxx', Dm(1,1), 'Dyy', Dm(2,2), 'Dzz', Dm(3,3), 'Dxy', Dm(1,2), 'Dxz', Dm(1,3), 'Dyz', Dm(2,3));
            for k = 1:15
                I = gpuDKI.Windex(k,:); e.(gpuDKI.Wnames{k}) = W(I(1), I(2), I(3), I(4));
            end
            % direct Kapp(n) = 3 Var_i(d_i(n)) / Dapp(n)^2 from the compartments
            kapp = @(n) 3 * (f(1) * sum((n*Dc{1}).*n, 2).^2 + f(2) * sum((n*Dc{2}).*n, 2).^2 - sum((n*Dm).*n, 2).^2) ./ sum((n*Dm).*n, 2).^2;
            % W(n) through gpuDKI's 15 elements and multiplicities = the direct value
            n  = randn(50, 3); n = n ./ vecnorm(n, 2, 2);
            Wn = gpuDKI.g4products(n) * cellfun(@(c) e.(c), gpuDKI.Wnames);
            testCase.verifyEqual(MD^2 * Wn ./ sum((n*Dm).*n, 2).^2, kapp(n), 'RelTol', 1e-10);
            T  = gpuDKI.kurtosis_metrics(e);
            % references: MK over 20000 Fibonacci directions, AK along V1, RK over 360 perpendicular directions
            N  = 20000; k = (0:N-1).' + 0.5; th = acos(1 - 2*k/N); ph = pi * (1 + sqrt(5)) * k;
            MKref = mean(kapp([sin(th).*cos(ph), sin(th).*sin(ph), cos(th)]));
            [V, E] = eig(Dm); [~, o] = max(diag(E)); u = V(:, o).';
            a  = [1 0 0]; if abs(u(1)) > 0.9; a = [0 1 0]; end
            e1 = cross(u, a); e1 = e1 / norm(e1); e2 = cross(u, e1); t = (0:359).' * pi / 360;
            AKref = kapp(u); RKref = mean(kapp(cos(t) .* e1 + sin(t) .* e2));
            testCase.verifyEqual(double(T.MD), MD, 'AbsTol', 1e-6);
            testCase.verifyEqual(double(T.MK), MKref, 'RelTol', 5e-3);
            testCase.verifyEqual(double(T.AK), AKref, 'RelTol', 1e-4);
            testCase.verifyEqual(double(T.RK), RKref, 'RelTol', 1e-3);
            testCase.verifyEqual(abs(double(squeeze(T.V1)).' * u.'), 1, 'AbsTol', 1e-6);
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

        function [y, mask, b, g, reg, mkTrue] = dataTwoRegions(snr)
            % 10x10x2 voxels, two halves (reg = 1 | 2) with constant, physically consistent tensors: Gaussian mixture of a
            % stick-like (2.2, 0.05, 0.05 um2/ms) and a zeppelin (1.8, 0.5, 0.5) compartment along x, stick fraction 0.4 |
            % 0.7 (as dataAnisotropic); mkTrue = [MK region 1, MK region 2]. Protocol as data(); real Gaussian noise, SNR
            % at b = 0 = snr
            rng(7);
            sz   = [10 10 2]; Nv = prod(sz);
            dirs = randn(3, 30); dirs = dirs ./ vecnorm(dirs);
            b    = [zeros(1,4), ones(1,30), 2*ones(1,30), 3*ones(1,30)];
            g    = [zeros(3,4), dirs, dirs, dirs];
            reg  = ones(sz); reg(6:end,:,:) = 2;
            fs   = [0.4 0.7]; P = struct(); Pr = cell(1, 2);
            for r = 1:2
                [D, W] = SmokeFit_DKITest.mixtureDW({diag([2.2 0.05 0.05]), diag([1.8 0.5 0.5])}, [fs(r) 1-fs(r)]);
                q = struct('S0', 1, 'Dxx', D(1,1), 'Dyy', D(2,2), 'Dzz', D(3,3), 'Dxy', D(1,2), 'Dxz', D(1,3), 'Dyz', D(2,3));
                for kw = 1:15; I = gpuDKI.Windex(kw,:); q.(gpuDKI.Wnames{kw}) = W(I(1), I(2), I(3), I(4)); end
                Pr{r} = q;
            end
            fn = fieldnames(Pr{1});
            for kf = 1:numel(fn); P.(fn{kf}) = reshape(Pr{1}.(fn{kf}) * (reg == 1) + Pr{2}.(fn{kf}) * (reg == 2), 1, Nv); end
            mkTrue = [gpuDKI.kurtosis_metrics(Pr{1}).MK, gpuDKI.kurtosis_metrics(Pr{2}).MK];
            s    = gpuDKI(b, g).FWD(P);                               % [Nb, Nv]
            y    = 400 * reshape(double(s).', [sz numel(b)]);
            y    = y + (400 / snr) .* randn(size(y));
            mask = true(sz);
        end

        function [y, mask, b, g] = dataAnisotropic(snr)
            % 6x6 voxels of white-matter-like tissue: a Gaussian mixture of an intra-axonal stick-like compartment
            % (2.2, 0.05, 0.05 um2/ms; fraction 0.5) and an extra-axonal zeppelin (1.8, 0.5, 0.5), random orientation;
            % D and W from the cumulant expansion of the mixture (physically consistent: signal decreasing with b).
            % Protocol as data(); real Gaussian noise at a b = 0 SNR of snr
            rng(2);
            sz = [6 6 1]; Nv = prod(sz);
            dirs = randn(3, 30); dirs = dirs ./ vecnorm(dirs);
            b    = [zeros(1,4), ones(1,30), 2*ones(1,30), 3*ones(1,30)];
            g    = [zeros(3,4), dirs, dirs, dirs];
            P = struct();
            for k = 1:Nv
                R  = SmokeFit_DTITest.rotation(2*pi*rand, pi*rand, 2*pi*rand);
                Dc = {R * diag([2.2 0.05 0.05]) * R.', R * diag([1.8 0.5 0.5]) * R.'}; fr = [0.5 0.5];
                [D, W] = SmokeFit_DKITest.mixtureDW(Dc, fr);
                P.S0(k) = 1; P.Dxx(k) = D(1,1); P.Dyy(k) = D(2,2); P.Dzz(k) = D(3,3); P.Dxy(k) = D(1,2); P.Dxz(k) = D(1,3); P.Dyz(k) = D(2,3);
                for kw = 1:15; I = gpuDKI.Windex(kw,:); P.(gpuDKI.Wnames{kw})(k) = W(I(1), I(2), I(3), I(4)); end
            end
            s    = gpuDKI(b, g).FWD(P);
            y    = reshape(double(s).', [sz numel(b)]) * 500;
            y    = y + (500 / snr) * randn(size(y));
            mask = true(sz);
        end

        function [Dm, W] = mixtureDW(Dc, f)
            % diffusion and kurtosis tensors of a Gaussian mixture: D = <D_i>, W = (3/MD^2) sym(<D_ij D_kl> - D_ij D_kl)
            Dm = 0; for c = 1:numel(Dc); Dm = Dm + f(c) * Dc{c}; end
            MD = trace(Dm) / 3; T4 = zeros(3,3,3,3);
            for i = 1:3; for j = 1:3; for k = 1:3; for l = 1:3
                m2 = 0; for c = 1:numel(Dc); m2 = m2 + f(c) * Dc{c}(i,j) * Dc{c}(k,l); end
                T4(i,j,k,l) = m2 - Dm(i,j) * Dm(k,l);
            end; end; end; end
            W = 3 / MD^2 * (T4 + permute(T4, [1 3 2 4]) + permute(T4, [1 4 3 2])) / 3;
        end

        function [wmin, dmin] = minWD(est)
            % smallest W(n) = sum W_ijkl n_i n_j n_k n_l and smallest Dapp(n) over 200 directions, per voxel
            rng(11); n = randn(200, 3); n = n ./ vecnorm(n, 2, 2);
            Nv = numel(est.Dxx); v = @(a) reshape(double(gather(a)), Nv, 1);
            Wv = zeros(Nv, 15); for kw = 1:15; Wv(:,kw) = v(est.(gpuDKI.Wnames{kw})); end
            wmin = min(Wv * gpuDKI.g4products(n).', [], 2);
            B  = [n(:,1).^2, n(:,2).^2, n(:,3).^2, 2*n(:,1).*n(:,2), 2*n(:,1).*n(:,3), 2*n(:,2).*n(:,3)];
            dmin = min([v(est.Dxx) v(est.Dyy) v(est.Dzz) v(est.Dxy) v(est.Dxz) v(est.Dyz)] * B.', [], 2);
        end

        function verifyMaps(testCase, out, metric, mask, tensorParam)
            C  = gpuDKI.contract(tensorParam);
            for k = 1:numel(C.modelParams) - 1
                p = C.modelParams{k};
                x = out.(metric).(p);
                if strcmp(p, 'S0') && isfield(out, 'S0Units'); x = x ./ max(out.signalScale, eps('single')); end   % bounds are relative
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
