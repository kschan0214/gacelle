%% demo_gpuESANDIX_NoisePropagation.m
%
% This demo provides examples on the utilisation of gpuESANDIX.m for parameter estimation with simulated data
% (spherical-mean signal of the Connectome 2.0 demo protocol: Delta = 13 and 30 ms, delta = 6 ms).
%
% Kwok-Shing Chan
% kchan2@mgh.harvard.edu
%
% Date created: 26 November 2026
% Date modified:
%
addpath('../../gacelle'); addpath_gacelle; % this is the path to 'gacelle' package
clear;
%% Simulate data
seed    = 23439; rng(seed); gpurng(seed);
Nsample = 1e3;      % #voxel
SNR     = 50;       % of one DWI at b = 0

% protocol (b in ms/um2, Delta and delta in ms)
bval    = [0 0.05 0.35 0.8 1.5 2.4 3.45 4.75 6.0   0 0.2 0.95 2.3 4.25 6.75 9.85 13.5 17.8];
BDELTA  = [13*ones(1,9) 30*ones(1,9)];
ldelta  = 6;
Nav     = [42 32 32 32 32 64 64 64 64   54 32 32 32 64 64 64 64 64];   % directions (b = 0: volumes) per shell

% ground truth
rnd     = @(r) single(rand(1, Nsample) * diff(r) + r(1));
pars    = struct('Rs', rnd([5 12]), 'fs', rnd([0.05 0.3]), 'fimp', rnd([0 0.15]), 'fa', rnd([0.1 0.8]), 'Da', rnd([1.5 3]), 'De', rnd([0.5 1.5]));
pars.ra = (1 - pars.fa) ./ rnd([2 50]);         % exchange time 2-50 ms

objGPU  = gpuESANDIX(bval, ldelta, BDELTA, 2, Nav);   % soma diffusivity 2 um2/ms (Olesen et al. 2022)
s       = objGPU.FWD(pars, 0);                  % spherical mean, [Nshell, Nsample]
% Gaussian noise on the spherical mean: SD (1/SNR)/sqrt(Ndir) per shell (shells in the order of objGPU.b)
y       = permute(s + randn(size(s)) ./ (SNR * sqrt(objGPU.Nav)), [3 2 4 1]);   % [1, Nsample, 1, Nshell]
mask    = true(size(y, 1:3));

%% Demo#1: askadam
rng(seed); gpurng(seed);
fitting          = [];
fitting.solver   = 'askadam';
fitting.lmax     = 0;
out_adam         = objGPU.estimate(y, mask, [], fitting);

%% Demo#2: MCMC (adaptive Metropolis-Hastings)
rng(seed); gpurng(seed);
fitting                     = [];
fitting.solver              = 'mcmc';
fitting.algorithm           = 'MH';
fitting.iteration           = 2e4;
fitting.burnin              = 0.5;
fitting.repetition          = 2;
fitting.parameterTransform  = 'sigmoid';
fitting.adaptStepSize       = true;
fitting.adaptCovariance     = true;
fitting.metric              = {'median','iqr'};
out_mcmc                    = objGPU.estimate(y, mask, [], fitting);

%% plot: estimates against the ground truth
field = {'Rs','fs','fimp','fa','Da','De','ra'};
figure; tiledlayout(1, numel(field) + 1, 'TileSpacing', 'compact');
for k = 1:numel(field)
    nexttile; scatter(pars.(field{k}), out_adam.final.(field{k}), 5, 'filled', 'MarkerFaceAlpha', .4); hold on
    scatter(pars.(field{k}), out_mcmc.median.(field{k}), 5, 'filled', 'MarkerFaceAlpha', .4); h = refline(1); h.Color = 'k';
    title(field{k}); xlabel('GT'); ylabel('Fitted');
end
nexttile; scatter((1-pars.fa)./pars.ra, out_adam.final.tex, 5, 'filled', 'MarkerFaceAlpha', .4); hold on
scatter((1-pars.fa)./pars.ra, out_mcmc.median.tex, 5, 'filled', 'MarkerFaceAlpha', .4); h = refline(1); h.Color = 'k';
title('tex (ms)'); xlabel('GT'); legend('askadam', 'MCMC (median)', 'Location', 'northwest');
