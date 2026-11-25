%% demo_noise_propagation.m
%
% This demo provides examples on the utilisation of gpuDTI.m for parameter estimation with simulated data: a
% signal-domain fit (askadam) of real-valued data with Gaussian noise, compared with the weighted log-linear fit
% used as its starting point.
%
% Kwok-Shing Chan
% kchan2@mgh.harvard.edu
%
% Date created: 23 November 2026
% Date modified:
%
addpath('../../gacelle'); addpath_gacelle; % this is the path to 'gacelle' package
clear;
%% Simulate data

% for reproducibility
seed        = 23439; rng(seed); gpurng(seed);
Nsample     = 1e3;  % #voxel
SNR         = 10;   % at b = 0, real-valued Gaussian noise (e.g. phase-corrected real data)

% protocol: 5 b = 0 + 30 directions at b = 1 and 2 ms/um2 (1000 s/mm2 = 1 ms/um2)
dirs        = randn(3,30); dirs = dirs ./ vecnorm(dirs);
b           = [zeros(1,5), ones(1,30), 2*ones(1,30)];
bvec        = [zeros(3,5), dirs, dirs];

% ground truth: axially symmetric tensors, random orientation, MD 0.5-1 um2/ms, FA 0.1-0.8
pars        = [];
pars.S0     = ones(1,Nsample,'single');
MD          = 0.5 + 0.5*rand(1,Nsample);
FA          = 0.1 + 0.7*rand(1,Nsample);
% eigenvalues l1 >= l2 = l3 with the given MD and FA: for (r, 1, 1), FA = (r - 1) / sqrt(r^2 + 2), so
% (1 - FA^2) r^2 - 2 r + (1 - 2 FA^2) = 0
r           = (1 + sqrt(1 - (1 - FA.^2) .* (1 - 2*FA.^2))) ./ (1 - FA.^2);     % l1 / l2
l2          = 3 * MD ./ (r + 2);
l1          = r .* l2;
v           = randn(3,Nsample); v = v ./ vecnorm(v);    % principal direction
D           = @(i,j) single(l2 .* (i==j) + (l1 - l2) .* v(i,:) .* v(j,:));
pars.Dxx = D(1,1); pars.Dyy = D(2,2); pars.Dzz = D(3,3); pars.Dxy = D(1,2); pars.Dxz = D(1,3); pars.Dyz = D(2,3);

objGPU      = gpuDTI(b, bvec);
s           = objGPU.FWD(pars);                         % [Nb, Nsample]

% real-valued Gaussian noise
y           = s + randn(size(s)) / SNR;
y           = permute(y, [2 3 4 1]);                    % [Nsample,1,1,Nb]
mask        = true(size(y,1:3));

%% askadam: signal-domain fit
fitting                 = [];
fitting.iteration       = 400;
fitting.initialLearnRate= 0.01;
out = objGPU.estimate(y, mask, [], fitting);

%% compare with the starting point (weighted log-linear fit of the positive signal)
fitting2    = objGPU.check_set_default(struct('solver','askadam'));
fitting2.lb = objGPU.lb; fitting2.ub = objGPU.ub;       % the askadam contract (no noise) after estimate
x0  = objGPU.estimate_prior(y ./ out.signalScale, mask, fitting2);
T0  = gpuDTI.tensor_metrics(x0, mask);

fprintf('MD bias (um2/ms): log-linear %.3f, gpuDTI %.3f\n', mean(T0.MD(:).'  - MD), mean(out.final.derived.MD(:).' - MD));
fprintf('FA bias         : log-linear %.3f, gpuDTI %.3f\n', mean(T0.FA(:).'  - FA), mean(out.final.derived.FA(:).' - FA));

figure;
subplot(1,2,1); plot(MD, T0.MD(:), '.', MD, out.final.derived.MD(:), '.'); refline(1,0); xlabel('true MD'); ylabel('estimated MD');
legend('log-linear', 'gpuDTI (askadam)', 'Location', 'northwest'); title(sprintf('MD, SNR %d', SNR));
subplot(1,2,2); plot(FA, T0.FA(:), '.', FA, out.final.derived.FA(:), '.'); refline(1,0); xlabel('true FA'); ylabel('estimated FA');
title(sprintf('FA, SNR %d', SNR));
