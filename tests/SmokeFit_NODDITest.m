classdef SmokeFit_NODDITest < matlab.unittest.TestCase
    % Tests for gpuNODDI, fitting.signalType 'full' (signal) and 'rotinv' (rotational invariants of order 0 and 2):
    %   - forward model vs a brute-force Watson average of stick / tensor signals over 20000 directions (no GPU);
    %   - free-water and b = 0 limits; the 'rotinv' model vs the invariants of the 'full' signal;
    %   - askadam fits recover a noisy phantom; mcmc (MH, ensemble) runs and stays within the bounds; input guards.
    % The validation against the UCL NODDI toolbox is in the GACELLE development notes (not a unit test: the
    % toolbox is not a GACELLE dependency).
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
        function testForwardModelBruteForce(testCase)
            [b, g] = SmokeFit_NODDITest.protocol();
            o  = gpuNODDI(b, g);
            N  = 20000; k = (0:N-1).' + 0.5; th = acos(1 - 2*k/N); ph = pi*(1+sqrt(5))*k;
            n  = [sin(th).*cos(ph), sin(th).*sin(ph), cos(th)];
            P  = [0.3 0.1 0.15 1.1 0.4;  0.7 0.25 0.05 0.3 -2.0;  0.5 0 0.6 2.0 1.0];     % ficvf fiso ODI theta phi
            for r = 1:size(P,1)
                kap = gpuNODDI.odi2kappa(P(r,3)); mu = [sin(P(r,4))*cos(P(r,5)), sin(P(r,4))*sin(P(r,5)), cos(P(r,4))];
                W   = exp(kap * ((n*mu.').^2 - 1)); W = W / sum(W);
                Eic = exp(-double(b) .* 1.7 .* (double(g) * n.').^2) * W;                 % Watson average of sticks
                t2  = W.' * (n*mu.').^2;
                dperp = 1.7 * (1 - P(r,1)); dpw = dperp + (1.7 - dperp)*t2; dtw = dperp + (1.7 - dperp)*(1 - t2)/2;
                Eec = exp(-double(b) .* (dtw + (dpw - dtw) .* (double(g)*mu.').^2));
                E   = (1 - P(r,2)) * (P(r,1)*Eic + (1 - P(r,1))*Eec) + P(r,2)*exp(-double(b)*3.0);
                s   = double(o.FWD(struct('S0', 1, 'ficvf', P(r,1), 'fiso', P(r,2), 'ODI', P(r,3), 'theta', P(r,4), 'phi', P(r,5))));
                testCase.verifyLessThan(max(abs(s - E)), 2e-4, sprintf('parameter set %d', r));
            end
            % limits: b = 0 gives S0; fiso = 1 gives free water
            s = o.FWD(struct('S0', 2, 'ficvf', 0.5, 'fiso', 1, 'ODI', 0.3, 'theta', 0.5, 'phi', 0.5));
            testCase.verifyEqual(double(s), 2 * exp(-double(b) * 3.0), 'AbsTol', 1e-5);
        end

        function testInvariantsMatchFullModel(testCase)
            % 'rotinv' model = invariants of the 'full' signal on dense directions
            sh = [1 2 3]; n = 200; k = (0:n-1).' + 0.5; th = acos(1 - 2*k/n); ph = pi*(1+sqrt(5))*k;
            gD = [sin(th).*cos(ph), sin(th).*sin(ph), cos(th)];
            b  = [0 0 kron(sh, ones(1, n))].'; g = [1 0 0; 1 0 0; repmat(gD, numel(sh), 1)];
            o  = gpuNODDI(b, g);
            p  = struct('S0', [1 1 1], 'ficvf', [0.2 0.6 0.9], 'fiso', [0 0.2 0.05], 'ODI', [0.05 0.3 0.7], 'theta', [0.3 1.2 2.5], 'phi', [0 1 -2]);
            S  = double(o.FWD(p));
            Y  = squeeze(o.invariants(reshape(S.', 3, 1, 1, []), true(3,1)));
            M  = double(o.FWD(rmfield(p, {'S0','theta','phi'}))).';
            testCase.verifyLessThan(max(abs(Y(:) - M(:))), 1e-5);
        end

        function testAskadamRecovers(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g, T] = SmokeFit_NODDITest.data(100);
            f   = struct('solver', 'askadam', 'lossFunction', 'L2', 'iteration', 2000);
            out = gpuNODDI(b, g).estimate(y, mask, [], f);
            SmokeFit_NODDITest.verifyMaps(testCase, out, 'final', mask, gpuNODDI(b, g), f);
            testCase.verifyLessThan(max(abs(out.final.ficvf(:) - T.ficvf(:))), 0.1, 'gpuNODDI ficvf');
            testCase.verifyLessThan(max(abs(out.final.ODI(:)   - T.ODI(:))),   0.1, 'gpuNODDI ODI');
            testCase.verifyEqual(size(out.final.fibreDir), [size(mask,1:3) 3]);
            testCase.verifyEqual(out.S0Units, 'data');
            testCase.verifyLessThan(median(abs(out.final.S0(mask) ./ T.S0(mask) - 1)), 0.05, 'gpuNODDI S0 (data units)');
            f.signalType = 'rotinv';
            out = gpuNODDI(b, g).estimate(y, mask, [], f);
            SmokeFit_NODDITest.verifyMaps(testCase, out, 'final', mask, gpuNODDI(b, g), f);
            testCase.verifyFalse(isfield(out.final, 'theta'));
            testCase.verifyLessThan(max(abs(out.final.ficvf(:) - T.ficvf(:))), 0.1, 'rotinv ficvf');
            testCase.verifyLessThan(max(abs(out.final.ODI(:)   - T.ODI(:))),   0.15, 'rotinv ODI');
        end

        function testMcmcRunsAndIsFinite(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, b, g] = SmokeFit_NODDITest.data(50);
            for st = {'full', 'rotinv'}
                f   = struct('solver','mcmc','algorithm','MH','iteration',200,'burnin',0.5,'thinning',5,'metric',{{'mean','std'}}, 'signalType', st{1});
                out = gpuNODDI(b, g).estimate(y, mask, [], f);
                SmokeFit_NODDITest.verifyMaps(testCase, out, 'mean', mask, gpuNODDI(b, g), f);
                f   = struct('solver','mcmc','algorithm','ensemble','Nwalker',8,'StepSize',2,'iteration',100, ...
                             'burnin',0.5,'thinning',5,'metric',{{'mean','std'}}, 'signalType', st{1});
                out = gpuNODDI(b, g).estimate(y, mask, [], f);
                SmokeFit_NODDITest.verifyMaps(testCase, out, 'mean', mask, gpuNODDI(b, g), f);
            end
        end

        function testGuards(testCase)
            [b, g] = SmokeFit_NODDITest.protocol();
            testCase.verifyError(@() gpuNODDI(b * 1000, g), 'gpuNODDI:bval');              % s/mm2
            testCase.verifyError(@() gpuNODDI(b, g(1:end-1, :)), 'gpuNODDI:bvec');
            o = gpuNODDI(b, g);
            testCase.verifyError(@() o.check_set_default(struct('signalType', 'sphericalmean')), 'gpuNODDI:signalType');
            testCase.verifyWarning(@() gpuNODDI(b(b > 0), g(b > 0, :)), 'gpuNODDI:noB0');
        end
    end

    methods (Static)
        function [b, g] = protocol()
            % b = 0 (x4) + 30 directions at b = 1, 2, 3 ms/um2
            rng(3); dirs = randn(30, 3); dirs = dirs ./ vecnorm(dirs, 2, 2);
            b = [zeros(1,4), ones(1,30), 2*ones(1,30), 3*ones(1,30)].';
            g = [repmat([1 0 0], 4, 1); dirs; dirs; dirs];
        end

        function [y, mask, b, g, T] = data(snr)
            seed = 1; rng(seed);
            [b, g] = SmokeFit_NODDITest.protocol();
            sz = [3 3 1]; Nv = prod(sz);
            T.S0 = reshape(500 * (0.8 + 0.4*rand(1,Nv)), sz);
            T.ficvf = reshape(0.3 + 0.5*rand(1,Nv), sz); T.fiso = reshape(0.1*rand(1,Nv), sz);
            T.ODI = reshape(0.1 + 0.4*rand(1,Nv), sz); T.theta = reshape(acos(rand(1,Nv)), sz); T.phi = reshape(2*pi*rand(1,Nv) - pi, sz);
            p  = structfun(@(x) reshape(x, 1, []), rmfield(T, 'S0'), 'UniformOutput', false); p.S0 = 1;
            s  = gpuNODDI(b, g).FWD(p);                                                   % [Nb, Nv]
            y  = reshape(double(s).', [sz numel(b)]) .* T.S0;
            y  = y + (T.S0 / snr) .* randn(size(y));
            mask = true(sz);
        end

        function verifyMaps(testCase, out, metric, mask, o, f)
            o = o.updateProperty(o.check_set_default(f));
            for k = 1:numel(o.modelParams)
                p = o.modelParams{k}; if strcmp(p, 'noise'); continue; end
                x = out.(metric).(p);
                if strcmp(p, 'S0') && isfield(out, 'S0Units'); x = x ./ max(out.signalScale, eps('single')); end   % bounds are relative
                testCase.verifyEqual(size(x, 1:3), size(mask, 1:3), p);
                testCase.verifyTrue(all(isfinite(x(:))), p);
                testCase.verifyTrue(all(x(mask) >= o.lb(k) - 1e-6 & x(mask) <= o.ub(k) + 1e-6), p);
            end
        end
    end
end
