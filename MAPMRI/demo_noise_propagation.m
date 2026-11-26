%% demo_noise_propagation.m
%
% Noise propagation of gpuMAPMRI on simulated data: two crossing Gaussian tensors and free water. For a Gaussian mixture
% the return-to-origin probability and the mean squared displacement are the volume-weighted sums of those of the
% compartments, so RTOP and MSD have an analytic truth. Solvers 'lsq' (closed form) and 'askadam'.
%
% Kwok-Shing Chan
% kchan2@mgh.harvard.edu
%
% Date created: 25 November 2026
% Date modified:
%
%% add paths
addpath('../../gacelle'); addpath_gacelle; % this is the path to 'gacelle' package
clear;

seed        = 23439; rng(seed); gpurng(seed);
Nsample     = 1e3;  % #voxel
SNR         = 30;   % at b = 0, real-valued Gaussian noise

%% protocol: b = 0 (x6) + 4 shells x 60 directions, Delta 13 ms, delta 6 ms
dirs        = randn(3,60); dirs = dirs ./ vecnorm(dirs);
b           = [zeros(1,6), 1*ones(1,60), 2.5*ones(1,60), 4*ones(1,60), 6*ones(1,60)];
bvec        = [zeros(3,6), dirs, dirs, dirs, dirs];
Delta = 13; delta = 6; tau = Delta - delta/3;
obj         = gpuMAPMRI(b, bvec, Delta, delta);

%% simulate: E = f1 G1 + f2 G2 + fw exp(-3 b); RTOP = sum f_k / ((4 pi tau)^1.5 sqrt(det D_k)), MSD = sum f_k 2 tau tr(D_k)
y = zeros(Nsample, 1, 1, numel(b)); rtop = zeros(Nsample, 1); msd = zeros(Nsample, 1);
for v = 1:Nsample
    f = rand(1, 3) .* [1 1 0.4]; f = f / sum(f);
    E = f(3) * exp(-b(:) * 3); rtop(v) = f(3) / (4*pi*tau*3)^1.5; msd(v) = f(3) * 2*tau*9;
    for k = 1:2
        l = [1.6 + 0.6*rand, 0.2 + 0.3*rand, 0.2 + 0.3*rand]; R = orth(randn(3)); D = R * diag(l) * R.';
        E = E + f(k) * exp(-b(:) .* sum((bvec.' * D) .* bvec.', 2));
        rtop(v) = rtop(v) + f(k) / ((4*pi*tau)^1.5 * sqrt(prod(l))); msd(v) = msd(v) + f(k) * 2*tau*sum(l);
    end
    y(v,1,1,:) = E + randn(size(E)) / SNR;
end
mask = true(Nsample, 1);

%% fit
out_lsq     = obj.estimate(y, mask, [], struct('solver', 'lsq'));
out_adam    = obj.estimate(y, mask, [], struct('solver', 'askadam'));

%% plot: estimated vs analytic RTOP and MSD
figure('Position', [100 100 900 400]);
subplot(1,2,1); scatter(rtop, out_adam.final.derived.RTOP(:), 5, 'filled'); hold on; scatter(rtop, out_lsq.final.derived.RTOP(:), 5, 'filled'); refline(1, 0);
xlabel('truth'); ylabel('estimate'); title('RTOP [1/um^3]'); legend('askadam', 'lsq', 'Location', 'northwest');
subplot(1,2,2); scatter(msd, out_adam.final.derived.MSD(:), 5, 'filled'); hold on; scatter(msd, out_lsq.final.derived.MSD(:), 5, 'filled'); refline(1, 0);
xlabel('truth'); ylabel('estimate'); title('MSD [um^2]');
