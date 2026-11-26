classdef AskadamParameterTransformTest < matlab.unittest.TestCase
    % askadam fitting.parameterTransform: round trip x -> z -> x of 'sigmoid', 'linear' and 'sine' (no GPU), the
    % option guard, and a small askadam fit with the opt-in 'sine' transform (finite, within the bounds, close to the
    % 'sigmoid' fit).
    %
    % Kwok-Shing Chan @ MGH

    properties (TestParameter)
        transform = {'sigmoid', 'linear', 'sine'}
    end

    methods (TestClassSetup)
        function addGacellePath(testCase) %#ok<MANU>
            testsDir    = fileparts(mfilename('fullpath'));
            projectRoot = fileparts(testsDir);
            addpath(projectRoot);
            addpath_gacelle(projectRoot);
        end
    end

    methods (Test)
        function testRoundTrip(testCase, transform)
            lb = [0 -1 0.1]; ub = [1 2 50]; names = {'a', 'b', 'c'};
            x  = struct('a', [0.01 0.5 0.99], 'b', [-0.9 0 1.9], 'c', [0.2 10 49]);
            z  = askadam.rescale_parameters(x, lb, ub, names, transform);
            x2 = askadam.unscale_parameters(z, lb, ub, names, transform);
            for k = 1:3
                testCase.verifyEqual(x2.(names{k}), x.(names{k}), 'AbsTol', 1e-9, names{k});
            end
            if strcmp(transform, 'sine')
                % sine: any z maps inside [lb, ub], and the bounds are reached at z = -pi/2, +pi/2
                zz = struct('a', [-pi/2 pi/2 10 -7], 'b', 0, 'c', 0);
                xx = askadam.unscale_parameters(zz, lb, ub, names, 'sine');
                testCase.verifyEqual(xx.a(1:2), [0 1], 'AbsTol', 1e-12);
                testCase.verifyTrue(all(xx.a >= 0 & xx.a <= 1));
            end
        end

        function testGuard(testCase)
            testCase.verifyError(@() askadam.check_set_default_basic(struct('parameterTransform', 'tanh')), 'askadam:parameterTransform');
        end

        function testSineFit(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b] = SmokeFit_IVIMTest.data();
            fs  = struct('solver', 'askadam', 'iteration', 500);
            o1  = gpuIVIM(b).estimate(y, mask, [], fs);
            fs.parameterTransform = 'sine';
            o2  = gpuIVIM(b).estimate(y, mask, [], fs);
            o   = gpuIVIM(b); o = o.updateProperty(struct('solver', 'askadam'));
            for k = 1:numel(o.modelParams)
                p = o.modelParams{k}; x = o2.final.(p);
                if strcmp(p, 'S0'); x = x(mask) ./ o2.signalScale(mask); end   % S0 is returned in data units; bounds are relative
                testCase.verifyTrue(all(isfinite(x(:))), p);
                testCase.verifyTrue(all(x(:) >= o.lb(k) & x(:) <= o.ub(k)), p);
            end
            testCase.verifyLessThan(max(abs(o2.final.D(:) - o1.final.D(:))), 0.1, 'D (sine vs sigmoid)');
        end
    end
end
