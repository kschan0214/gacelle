classdef AskadamEpsilonScalingTest < matlab.unittest.TestCase
    % Tests of fitting.adamupdateEpsilonScaling in askadam.m:
    %   - default is 'none'; an unknown value errors askadam:adamupdateEpsilonScaling (Tier 1, no GPU);
    %   - 'voxel' with epsilon e gives bitwise the same fit as 'none' with epsilon e/Nvox (Tier 2);
    %   - 'voxel' makes the per-voxel result independent of the volume size: the same voxels fitted alone and
    %     replicated 4x in one volume agree to rounding level (Tier 2).
    % Data: synthetic mono-exponential decay (gpuR2starMapping).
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
        function testDefaultIsNone(testCase)
            f = askadam.check_set_default_basic(struct());
            testCase.verifyEqual(f.adamupdateEpsilonScaling, 'none');
            testCase.verifyEqual(f.adamupdateEpsilon, 1e-8);
        end

        function testInvalidValueErrors(testCase)
            testCase.verifyError(@() askadam.check_set_default_basic(struct('adamupdateEpsilonScaling','volume')), ...
                'askadam:adamupdateEpsilonScaling');
        end

        function testVoxelEqualsScaledEpsilon(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, te] = AskadamEpsilonScalingTest.data(1);
            Nv = nnz(mask);
            f = struct('solver','askadam','start','default','iteration',300);
            fA = f; fA.adamupdateEpsilonScaling = 'voxel'; fA.adamupdateEpsilon = 1e-8;
            fB = f; fB.adamupdateEpsilon = 1e-8 / Nv;
            rng(7); gpurng(7); outA = gpuR2starMapping(te).estimate(y, mask, fA);
            rng(7); gpurng(7); outB = gpuR2starMapping(te).estimate(y, mask, fB);
            testCase.verifyTrue(isequaln(gather(outA.final.R2star), gather(outB.final.R2star)));
            testCase.verifyTrue(isequaln(gather(outA.final.M0), gather(outB.final.M0)));
        end

        function testVoxelVolumeInvariance(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, te] = AskadamEpsilonScalingTest.data(1);
            yR = repmat(y, [1 1 4 1]); mR = repmat(mask, [1 1 4]);
            % transform and learning rate pinned to gpuR2starMapping's defaults before 25 Nov 2026 ('sigmoid', 1e-3, no
            % decay): with 'linear' or the larger class learning rate the volume dependence is 0.03-0.08 1/s (0.1% of the
            % R2* range), above this tight threshold; the test is about epsilon
            f = struct('solver','askadam','start','default','iteration',2000,'adamupdateEpsilonScaling','voxel','parameterTransform','sigmoid', ...
                       'initialLearnRate',1e-3,'decayRate',0);
            r1 = gather(gpuR2starMapping(te).estimate(y,  mask, f).final.R2star);
            rR = gather(gpuR2starMapping(te).estimate(yR, mR,   f).final.R2star);
            d  = abs(rR - repmat(r1, [1 1 4]));
            testCase.verifyLessThan(median(d(:)), 1e-2);          % 1/s; R2* range 5-80 1/s
        end
    end

    methods (Static)
        function [y, mask, te] = data(seed)
            rng(seed);
            n  = [16 16 2]; te = linspace(2e-3, 40e-3, 10);
            M0 = 0.5 + rand(n); R2 = 5 + 75*rand(n);
            y  = single(M0 .* exp(-permute(te, [1 3 4 2]) .* R2) + 0.01*randn([n numel(te)]));
            mask = true(n);
        end
    end
end
