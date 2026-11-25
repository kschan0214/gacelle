%% demo_noise_propagation.m
%
% This demo provides examples on the utilisation of gpuNODDI.m for parameter
% estimation with simulated data: the full signal ('full', with the fibre
% direction) and the rotational invariants of order 0 and 2 ('rotinv').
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
Nsample     = 2e3;  % #voxel
SNR         = 30;   % at b0

% two-shell protocol, b-values in ms/um2 (1000 s/mm2 = 1 ms/um2): 6 b = 0, 30 directions at b = 1 and 60 at b = 2
dirs        = randn(90, 3); dirs = dirs ./ vecnorm(dirs, 2, 2);
b           = [zeros(1,6), ones(1,30), 2*ones(1,60)].';
bvec        = [repmat([1 0 0], 6, 1); dirs];

% Parameter range for forward simulation
ficvf_range = [0.1, 0.9];
fiso_range  = [0, 0.3];
ODI_range   = [0.05, 0.8];

% generate ground truth (random fibre directions)
pars        = [];
pars.S0     = ones(1,Nsample,'single');
pars.ficvf  = single(rand(1,Nsample) * diff(ficvf_range) + min(ficvf_range));
pars.fiso   = single(rand(1,Nsample) * diff(fiso_range)  + min(fiso_range));
pars.ODI    = single(rand(1,Nsample) * diff(ODI_range)   + min(ODI_range));
pars.theta  = single(acos(2*rand(1,Nsample) - 1));
pars.phi    = single(2*pi*rand(1,Nsample) - pi);
objGPU      = gpuNODDI(b, bvec);
s           = objGPU.FWD(pars);

% Let's assume Gaussian noise for simplicity
y       = s + randn(size(s)) / SNR;
y       = permute(y,[3 2 4 1]);     % [1, Nsample, 1, Nb]
mask    = ones(size(y,1:3)) > 0;

%% askadam estimation, full signal (default) and rotational invariants
rng(seed); gpurng(seed);

fitting             = [];
fitting.solver      = 'askadam';
fitting.lossFunction= 'L2';
out_full            = gpuNODDI(b, bvec).estimate(y, mask, [], fitting);

fitting.signalType  = 'rotinv';
out_rotinv          = gpuNODDI(b, bvec).estimate(y, mask, [], fitting);

%% mcmc estimation (a new object per fit: fit() adapts the parameter list to the solver)
rng(seed); gpurng(seed);

fitting             = [];
fitting.solver      = 'mcmc';
fitting.algorithm   = 'MH';
fitting.iteration   = 20000;
fitting.burnin      = 0.5;
fitting.thinning    = 10;
fitting.metric      = {'median','std'};
out_mcmc            = gpuNODDI(b, bvec).estimate(y, mask, [], fitting);

%% plot
pn = {'ficvf','ODI','fiso'};
figure;
for k = 1:numel(pn)
    subplot(3,3,k);   scatter(pars.(pn{k}), out_full.final.(pn{k})(:), 5, 'filled');   refline(1,0); title(['askadam full: ' pn{k}]);   xlabel('truth'); ylabel('estimate');
    subplot(3,3,k+3); scatter(pars.(pn{k}), out_rotinv.final.(pn{k})(:), 5, 'filled'); refline(1,0); title(['askadam rotinv: ' pn{k}]); xlabel('truth'); ylabel('estimate');
    subplot(3,3,k+6); scatter(pars.(pn{k}), out_mcmc.median.(pn{k})(:), 5, 'filled');  refline(1,0); title(['mcmc full: ' pn{k}]);      xlabel('truth'); ylabel('estimate');
end
