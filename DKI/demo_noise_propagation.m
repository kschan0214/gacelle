%% demo_noise_propagation.m
%
% This demo provides examples on the utilisation of gpuDKI.m for parameter estimation with simulated data: a
% signal-domain fit (askadam) of real-valued data with Gaussian noise, compared with the weighted log-linear fit used as
% its starting point.
%
% Kwok-Shing Chan
% kchan2@mgh.harvard.edu
%
% Date created: 24 November 2026
% Date modified:
%
addpath('../../gacelle'); addpath_gacelle; % this is the path to 'gacelle' package
clear;
%% Simulate data

% for reproducibility
seed        = 23439; rng(seed); gpurng(seed);
Nsample     = 1e3;  % #voxel
SNR         = 30;   % at b = 0, real-valued Gaussian noise

% protocol: 5 b = 0 + 30 directions at b = 1, 2 and 3 ms/um2 (1000 s/mm2 = 1 ms/um2)
dirs        = randn(3,30); dirs = dirs ./ vecnorm(dirs);
b           = [zeros(1,5), ones(1,30), 2*ones(1,30), 3*ones(1,30)];
bvec        = [zeros(3,5), dirs, dirs, dirs];

% ground truth: axially symmetric diffusion tensors (MD 0.6-1 um2/ms, FA 0.1-0.7, random orientation) and isotropic
% kurtosis tensors with kurtosis K0 0.5-1.2 (W1111 = W2222 = W3333 = K0, W1122 = W1133 = W2233 = K0/3)
MD          = 0.6 + 0.4*rand(1,Nsample);
FA          = 0.1 + 0.6*rand(1,Nsample);
K0          = 0.5 + 0.7*rand(1,Nsample);
r           = (1 + sqrt(1 - (1 - FA.^2) .* (1 - 2*FA.^2))) ./ (1 - FA.^2);   % l1 / l2 of (l1, l2, l2)
l2          = 3 * MD ./ (r + 2);
l1          = r .* l2;
v           = randn(3,Nsample); v = v ./ vecnorm(v);
D           = @(i,j) single(l2 .* (i==j) + (l1 - l2) .* v(i,:) .* v(j,:));
pars        = struct('S0', ones(1,Nsample,'single'), 'Dxx', D(1,1), 'Dyy', D(2,2), 'Dzz', D(3,3), ...
                     'Dxy', D(1,2), 'Dxz', D(1,3), 'Dyz', D(2,3));
for k = 1:15; pars.(gpuDKI.Wnames{k}) = zeros(1,Nsample,'single'); end
pars.W1111 = single(K0); pars.W2222 = single(K0); pars.W3333 = single(K0);
pars.W1122 = single(K0/3); pars.W1133 = single(K0/3); pars.W2233 = single(K0/3);

objGPU      = gpuDKI(b, bvec);
s           = objGPU.FWD(pars);                         % [Nb, Nsample]
truth       = gpuDKI.kurtosis_metrics(structfun(@(a) reshape(double(a), [], 1), pars, 'UniformOutput', false));

% real-valued Gaussian noise
y           = s + randn(size(s)) / SNR;
y           = permute(y, [2 3 4 1]);                    % [Nsample,1,1,Nb]
mask        = true(size(y,1:3));

%% askadam: signal-domain fit (default settings)
out = objGPU.estimate(y, mask, [], struct('solver','askadam'));

%% compare with the starting point (weighted log-linear fit of the positive signal)
fitting2    = objGPU.check_set_default(struct('solver','askadam'));
fitting2.lb = objGPU.lb; fitting2.ub = objGPU.ub;       % the askadam contract (no noise) after estimate
x0  = objGPU.estimate_prior(y ./ out.signalScale, mask, fitting2);
T0  = gpuDKI.kurtosis_metrics(x0, mask);

fprintf('MK bias: log-linear %.3f, gpuDKI %.3f\n', mean(T0.MK(:) - truth.MK(:)), mean(out.final.derived.MK(:) - truth.MK(:)));
fprintf('MD bias (um2/ms): log-linear %.3f, gpuDKI %.3f\n', mean(T0.MD(:) - truth.MD(:)), mean(out.final.derived.MD(:) - truth.MD(:)));

figure;
subplot(1,2,1); plot(truth.MK(:), T0.MK(:), '.', truth.MK(:), out.final.derived.MK(:), '.'); refline(1,0);
xlabel('true MK'); ylabel('estimated MK'); legend('log-linear', 'gpuDKI (askadam)', 'Location', 'northwest'); title(sprintf('MK, SNR %d', SNR));
subplot(1,2,2); plot(truth.MD(:), T0.MD(:), '.', truth.MD(:), out.final.derived.MD(:), '.'); refline(1,0);
xlabel('true MD'); ylabel('estimated MD'); title(sprintf('MD, SNR %d', SNR));
