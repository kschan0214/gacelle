classdef SmokeFit_MAPMRITest < matlab.unittest.TestCase
    % Smoke tests for gpuMAPMRI.
    %   Tier 2 (GPU): a single Gaussian tensor is reproduced exactly (RTOP, MSD analytic; NG = 0) without regularisation;
    %   every solver ('lsq', 'askadam', 'mcmc', 'admm') runs on a crossing-fibre phantom, askadam converges to the
    %   least-squares solution, coefficients are normalised (E(0) = 1) and S0 is in data units; the isotropic basis runs.
    %   No GPU: guards (b units, one diffusion time, solver / basis / order), index matrix sizes.
    %
    % Kwok-Shing Chan @ MGH

    methods (TestClassSetup)
        function addGacellePath(testCase) %#ok<MANU>
            testsDir    = fileparts(mfilename('fullpath'));
            projectRoot = fileparts(testsDir);
            addpath(projectRoot);
            addpath_gacelle(projectRoot);
        end
    end

    methods (Test)
        function testGuards(testCase)
            [~, b, g] = SmokeFit_MAPMRITest.protocol();
            testCase.verifyError(@() gpuMAPMRI(b * 1000, g, 13, 6), 'gpuMAPMRI:bUnit');
            testCase.verifyError(@() gpuMAPMRI(b, g, [13 30 * ones(1, numel(b) - 1)], 6), 'gpuMAPMRI:diffusionTime');
            testCase.verifyError(@() gpuMAPMRI.check_set_default(struct('solver', 'lbfgs')), 'gpuMAPMRI:solver');
            testCase.verifyError(@() gpuMAPMRI.check_set_default(struct('basis', 'shore')), 'gpuMAPMRI:basis');
            testCase.verifyError(@() gpuMAPMRI.check_set_default(struct('radialOrder', 5)), 'gpuMAPMRI:radialOrder');
            testCase.verifyEqual(size(gpuMAPMRI.index_matrix(6, 'anisotropic'), 1), 50);
            testCase.verifyEqual(size(gpuMAPMRI.index_matrix(6, 'isotropic'), 1), 50);
            testCase.verifyEqual(size(gpuMAPMRI.index_matrix(4, 'anisotropic'), 1), 22);
        end

        function testGaussianExact(testCase)
            % E = exp(-b g'Dg): with lambda = 0 the anisotropic basis reproduces it exactly
            gacelletest.assumeGPU(testCase);
            [o, b, g] = SmokeFit_MAPMRITest.protocol();
            rng(1); Nv = 8; Y = zeros(Nv, 1, 1, numel(b)); mu = zeros(3, Nv);
            for v = 1:Nv
                l = sort([1.5 + rand, 0.3 + 0.4*rand, 0.2 + 0.3*rand], 'descend'); R = orth(randn(3)); D = R * diag(l) * R.';
                Y(v,1,1,:) = 300 * exp(-b(:) .* sum((g * D) .* g, 2)); mu(:, v) = sqrt(2 * o.tau * l(:));
            end
            out = o.estimate(Y, true(Nv, 1), [], struct('solver', 'lsq', 'laplacianWeight', 0));
            testCase.verifyLessThan(max(abs(out.final.derived.RTOP(:).' ./ (1 ./ (sqrt(8*pi^3) * prod(mu, 1))) - 1)), 1e-4, 'RTOP');
            testCase.verifyLessThan(max(abs(out.final.derived.MSD(:).' ./ sum(mu.^2, 1) - 1)), 1e-4, 'MSD');
            testCase.verifyLessThan(max(out.final.derived.NG(:)), 1e-3, 'NG');
            testCase.verifyLessThan(max(abs(out.final.S0(:) / 300 - 1)), 1e-4, 'S0 in data units');
            testCase.verifyEqual(out.S0Units, 'data');
        end

        function testSolvers(testCase)
            gacelletest.assumeGPU(testCase);
            [o, y, m] = SmokeFit_MAPMRITest.phantom(30);
            Bm = gpuMAPMRI.b_mat(gpuMAPMRI.index_matrix(6, 'anisotropic'), 'anisotropic');
            ls = o.estimate(y, m, [], struct('solver', 'lsq', 'laplacianWeight', 0.2));
            ad = o.estimate(y, m, [], struct('solver', 'askadam', 'laplacianWeight', 0.2, 'iteration', 500));
            testCase.verifyLessThan(median(abs(ad.final.derived.RTOP(:) ./ ls.final.derived.RTOP(:) - 1)), 1e-3, 'askadam -> least squares');
            % E(0) = 1 after normalisation
            C = cell2mat(arrayfun(@(k) double(ls.final.(sprintf('c%d', k))(:)), 1:50, 'UniformOutput', false));
            testCase.verifyLessThan(max(abs(C * Bm - 1)), 1e-6, 'E(0) = 1');
            % mcmc (adaptive MH by default): finite, close to least squares
            mc = o.estimate(y, m, [], struct('solver', 'mcmc', 'laplacianWeight', 0.2, 'iteration', 3000, 'burnin', 0.5, 'thinning', 5, 'metric', {{'mean', 'std'}}));
            testCase.verifyTrue(all(isfinite(mc.mean.derived.RTOP(:))));
            testCase.verifyGreaterThan(median(double(mc.std.c2(:))), 1e-4, 'mcmc chains move');
            testCase.verifyLessThan(median(abs(mc.mean.derived.RTOP(:) ./ ls.final.derived.RTOP(:) - 1)), 0.05, 'mcmc mean');
            % admm: fewer negative propagator values than least squares
            pa = o.estimate(y, m, [], struct('solver', 'admm', 'laplacianWeight', 0.2));
            testCase.verifyTrue(all(isfinite(pa.final.derived.RTOP(:))));
            testCase.verifyLessThan(median(abs(pa.final.derived.MSD(:) ./ ls.final.derived.MSD(:) - 1)), 0.1, 'admm close to least squares');
        end

        function testIsotropicAndGCV(testCase)
            gacelletest.assumeGPU(testCase);
            [o, y, m] = SmokeFit_MAPMRITest.phantom(30);
            out = o.estimate(y, m, [], struct('solver', 'lsq', 'basis', 'isotropic'));
            testCase.verifyTrue(all(isfinite(out.final.derived.RTOP(:))) && all(out.final.derived.MSD(:) > 0));
            testCase.verifyTrue(all(out.lambda(:) >= 1e-5 & out.lambda(:) <= 10), 'GCV weight in its bounds');
        end
    end

    methods (Static)
        function [o, b, g] = protocol()
            % b = 0 (x4) + 3 shells (1, 2.5, 5 ms/um2) x 30 directions, Delta 13 ms, delta 6 ms
            rng(2); dirs = randn(3, 30); dirs = dirs ./ vecnorm(dirs);
            b = [zeros(1,4), ones(1,30), 2.5*ones(1,30), 5*ones(1,30)].';
            g = [zeros(4,3); dirs.'; dirs.'; dirs.'];
            o = gpuMAPMRI(b, g, 13, 6);
        end

        function [o, y, mask] = phantom(snr)
            % 30 voxels: two crossing Gaussian tensors + free water, real Gaussian noise at a b = 0 SNR of snr
            [o, b, g] = SmokeFit_MAPMRITest.protocol();
            rng(3); Nv = 30; y = zeros(Nv, 1, 1, numel(b));
            for v = 1:Nv
                f = [0.45 0.35 0.2]; E = f(3) * exp(-b * 3);
                for k = 1:2
                    R = orth(randn(3)); D = R * diag([2.0 0.3 0.3]) * R.';
                    E = E + f(k) * exp(-b .* sum((g * D) .* g, 2));
                end
                y(v,1,1,:) = 500 * E + (500 / snr) * randn(size(E));
            end
            mask = true(Nv, 1);
        end
    end
end
