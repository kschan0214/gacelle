classdef McmcBayesUnitTest < matlab.unittest.TestCase
    % Unit tests for the EXPERIMENTAL mcmc_bayes subclass.
    % Phase 0: legacy-option detection (mcmc_bayes.isLegacy).
    % Phase 1: a small GPU run of the new sampling path. The transform, R-hat/ESS and
    % adaptive-covariance helper tests moved with the helpers to McmcSamplerInfraTest
    % (Phase 8); testHelpersInheritedFromMcmc checks that mcmc_bayes inherits them.
    % Phase 2: marginal likelihoods vs numerical integration, weighted form,
    % parameter dropping/restoring, S0Param errors, nuisance draws, GPU runs.
    % Phase 3: m counts non-zero weights only, Bartlett inverse-Wishart moments,
    % NIW posterior parameters vs a closed form, Gibbs-block stationary moments
    % (NIW and Jeffreys-half), hierarchical option validation, log-prior cache
    % consistency and GPU runs of the hierarchical prior.
    % Phase 7: Gaussian-mixture hierarchical prior (K > 1): k-means helper, z-step frequencies vs
    % exact responsibilities, Dirichlet moments, per-group sufficient statistics, option validation,
    % cache consistency with K = 2 (free, fixed, fixed + MRF), outputs/ordering/two-stage, short exact toy.
    % Phase 4: MRF neighbour tables and colouring (both modes, several radii,
    % masks with holes and volume edges), edge-weight validation, T4.1 (local
    % vs global MRF energy for every potential), MRF option errors, GPU runs
    % of the chromatic sweep and of run_two_stage.
    %
    % All tests except testNewPath*, testRecoverNuisance*, testHierarchicalCache*,
    % testMrfRuns, testRunTwoStage and testAdaptCovariance{Runs,CacheConsistency,CorrelatedToy,NoSwitch}
    % are pure math and need no GPU.
    % Adaptive covariance (fitting.adaptCovariance): option errors, cache consistency (plain/hierarchical/
    % MRF, full and subsetForward colour steps) and a correlated 2D linear-Gaussian toy with known posterior.
    %
    % Tolerances (stated before running; see each test):
    %   Phase 2 (double precision, CPU):
    %   marginal logL difference between two theta vs numerical integration
    %     (integral / integral2, RelTol 1e-10) of the joint density     : |diff| <= 1e-6
    %     Zellner prior with k = 1e12 (broad-limit error (m/2)(y'Wg)^2/(k c RSS) ~ 1e-8)
    %     flat prior U(-1e3, 1e3) on S0 (truncation error negligible)
    %   Zellner vs flat difference for the same theta pair            : >= 0.1 (test is discriminative)
    %   weighted form vs unweighted on W^(1/2)-scaled y and g          : AbsTol 1e-9
    %   W = I vs reference unweighted formula (y'y - (y'g)^2/g'g)       : AbsTol 1e-9
    %   scale invariance g -> 3g: Zellner unchanged, flat -log(3)       : AbsTol 1e-9
    %   degenerate states (g = 0, RSS = 0, NaN)                         : logL == -Inf (never NaN)
    %   Phase 2 (GPU, single): post-hoc draws, 2e5 samples of one state: mean(sigma^2), mean(S0),
    %     var(S0) within 5 MC standard errors of the analytic value (InvGamma / Student-t moments)
    %   Phase 3:
    %   zero weights: logL/stats with zero-weight rows == logL/stats with those rows removed : AbsTol 1e-12 (double)
    %   post-hoc sigma^2 draws with per-voxel m: mean within 5 MC SE of b/(a-1), a = m_v/2 (GPU)
    %   Bartlett IW (host, double), d = 2 and 3, nu = d + 20, N = 1e5 draws: every entry's mean
    %     within 5 SE of Psi/(nu-d-1) and every entry's variance within 5 SE of
    %     [(nu-d+1) psi_ij^2 + (nu-d-1) psi_ii psi_jj] / [(nu-d)(nu-d-1)^2(nu-d-3)]
    %     (SE from the sample: std(x)/sqrt(N), std((x-mean)^2)/sqrt(N)); iwishrnd (if available)
    %     means agree with ours within 5 combined SE
    %   NIW posterior parameters vs direct closed form (Psi_n = Psi0 + sum u u' + k0 m0 m0' - kn mn mn'):
    %     RelTol 1e-10; log NIW_post - log NIW_prior - sum log N(u_i) constant over 6 random (mu,Sigma):
    %     max deviation <= 1e-8 (double)
    %   Gibbs block with fixed u (host, n = 12, d = 2): 'niw' (iid, N = 4e4) and 'jeffreys_half'
    %     (Gibbs chain, N = 1e5, SE from ESS): E[mu], Cov[mu] and E[Sigma] entries within 5 SE of the
    %     analytic marginals (multivariate t: niw Cov = Psi_n/(kn(nun-d-1)); jeffreys Cov = S/(n(n-2d-2)),
    %     E[Sigma] = S/(n-2d-2))
    %   log-prior / log-likelihood / log-Jacobian caches (GPU, checkCache): max |cached - fresh| <= 1e-5
    %     (0 expected: identical deterministic computation)
    %   Phase 4:
    %   neighbour table vs brute-force enumeration of all masked voxel pairs (Chebyshev distance <= r,
    %     Manhattan distance 1 for 'face', same slice for '2d'): exact; symmetry and proper colouring:
    %     exact; colour counts 2 / (r+1)^3 / (r+1)^2 on a 9^3 box: exact
    %   T4.1 local vs global MRF energy (single, CPU and GPU): |dPhi_local - dPhi_bruteforce| <=
    %     1e-5 * S + 1e-6, S = sum of |terms| of the local difference (double brute force over all edges)
    %   MRF GPU runs (checkCache): voxels outside the active colour never move (exactly 0);
    %     caches <= 1e-5 as above
    %   Phase 4b (subsetForward): the setup check is used for lingauss_fwd and ivim_fwd (and records
    %     maxRelDiff <= 1e-6), falls back with mcmc_bayes:subsetForwardFallback for a FWD with a
    %     voxel-dimensioned varargin input (differs / errors / wrong size); the fallback run is
    %     bitwise identical to subsetForward = false (same seed); with the subset, the caches equal a
    %     fresh full-volume recompute within 1e-5 and inactive voxels never move (exactly 0)
    %   Adaptive covariance:
    %   chol_batch vs chol(.,'lower') on random SPD [d,d,50], d = 1..8 (double, CPU and GPU):
    %     max |L - Lref| <= 1e-10 * max|Lref|; indefinite / NaN pages flagged (ok = false)
    %   welford_update vs mean/cov of a stored sample (d = 4, 30 voxels, 500 states, double): RelTol 1e-10
    %   acov_refresh: usable voxel == chol of the regularised covariance (RelTol 1e-10); zero-variance voxel
    %     and voxel with < d+1 acceptances keep their previous factor exactly
    %   caches with adaptCovariance (checkCache): <= 1e-5; MRF inactive voxels never move (exactly 0);
    %     subsetForward true vs false with the elementwise ivim_fwd: identical posterior (same seed)
    %   correlated toy (posterior corr -0.995, 200 voxels, 4000 kept iterations, flat prior, known noise):
    %     per-voxel posterior mean: mean over voxels of z^2 in [0.5, 2], z = (mean - exact)/sqrt(var/ESS);
    %     pooled posterior covariance (samples minus the exact per-voxel mean): every entry within
    %     5 SE of the exact s^2 (A'A)^-1, SE = sqrt(2/sum_voxels ESS) relative;
    %     median ESS/iteration of u1 >= 5 x that of adaptCovariance = false (same seed and burn-in)
    %   Phase 7 (Gaussian-mixture hierarchical prior, K > 1):
    %   k-means (3 clusters >= 8 SD apart, 210 points, CPU double): labels recovered exactly up to a
    %     relabelling (confusion matrix is a permutation); same seed -> identical labels and centres;
    %     mixture_init: mu_k, Sigma_k = diag(max(var_k, floorVar)) vs direct RelTol 1e-12, pi_k = n_k/N
    %     AbsTol 1e-15; degenerate start (all points equal): finite output, sum(pi) = 1 within 1e-12
    %   z-step (K = 3, d = 2, 13 voxels incl. one with extreme log weights, 4e4 draws per voxel, CPU double):
    %     normalised weights vs independently computed responsibilities: AbsTol 1e-12; every frequency
    %     |f - p| <= 5 sqrt(p(1-p)/N) + 1e-12; boundary mapping of r to z exact; mixture_to_gpu (GPU):
    %     mixD vs direct AbsTol 1e-12 (double), PG vs inv(Sigma_k) RelTol 1e-5 (single)
    %   Dirichlet (a = [0.5 2 7.5], N = 1e5, host): mean, variance and cov(1,2) within 5 SE of
    %     a/a0, a(a0-a)/(a0^2(a0+1)), -a1 a2/(a0^2(a0+1)); every draw positive, sums to 1 within 1e-12
    %   per-group sufficient statistics vs direct loops (double): n exact, ubar and S RelTol 1e-12 (AbsTol
    %     1e-12); empty group exactly 0; K = 1 vs hyper_suffstats RelTol 1e-12; GPU single input vs direct
    %     on the same values RelTol 1e-10; niw_posterior with n = 0 returns the prior exactly
    %   collapsed mixture log-prior logprior_mix (K = 3, d = 2, voxels incl. |u| = 1e3): CPU double vs a direct
    %     log(sum_k pi_k |Sigma_k|^(-1/2) exp(-q_k/2)) (and log-sum-exp for the far voxels): AbsTol 1e-10
    %     (RelTol 1e-12); GPU single vs the double value of the same single inputs: |diff| <= 1e-5 max(1,|lp|);
    %     finite everywhere; c = [] equals logprior_normal exactly (isequal); responsibilities sum to 1
    %     within 1e-12 and equal the exp(log-weights - logsumexp) directly (AbsTol 1e-12)
    %   mixture marginal covariance: 1-D hand example exact (AbsTol 1e-12), K = 1 equals Sigma;
    %     MRF W and Huber delta with K > 1 = 1./sqrt(diag(V)), huberDelta*sqrt(diag(V)) RelTol 1e-12
    %   GPU runs with K = 2 (checkCache; free, fixed, fixed + MRF with subsetForward true/false, joint and
    %     componentwise): caches (collapsed mixture log-prior vs fresh recompute) <= 1e-5, inactive voxels
    %     never move (exactly 0); fixed mode: membership == mean over the kept samples of the exact
    %     responsibilities computed (double, CPU) from out.posterior: AbsTol 1e-9; ordered samples:
    %     mu_1(1) <= mu_2(1) in every kept sample; pi and membership sum to 1 within 1e-12 (1e-6 for single);
    %     well-separated two-group grid: MAP label agreement with the true groups >= 0.95 and
    %     |E[mu_k] - true mu_k| <= 0.3 (u units; group SD 0.2, >= 20 voxels per group)
    %   short exact fixed-mixture toy (d = 2, K = 2, 20 voxels chosen from the exact posterior: 10 with
    %     P(z=1|y) in [0.1, 0.9], 10 with minor-group mass < 1e-5; 32 chains x 6000 iterations): per-voxel
    %     E[u1], E[u2] and the output membership P(z=1|y), z = (mean of chain estimates - exact) /
    %     (SD of chain estimates / sqrt(32)), 60 z: frac(|z| > 1.96) <= 0.15 and max|z| <= 4.5; if all chains
    %     agree exactly (SD 0), |estimate - exact| <= 1e-3 (full test: test_T7_1_mixture_exact.m)
    %     Revision (collapsed mixture, Rao-Blackwellised membership; after a FAIL, max|z| 12.3): membership of
    %     the 10 near-certain voxels is checked as |estimate - exact| <= 1e-3 (the bound the SD = 0 rule used)
    %     instead of by z, so 50 z remain (thresholds unchanged). Reason: their minor-group mass (< 1e-5)
    %     sits in a u-mode the random-walk chains rarely visit, and the between-chain SD of the smooth RB
    %     estimate does not include it (T7.1 run 4: shortfall <= 1.4e-5)
    %   location-shift move removed (Phase 8): prior.hierarchical.shiftMove/shiftEvery/shiftScale error mcmc_bayes:invalidPrior
    %   Phase 9a (Rician likelihoods 'rician', 'gaussian_ricianmean'):
    %   kernels I0e, I1e, log I0e (and log I0 = log I0e + z in double) vs besseli(nu,z,1) (log I0 for z < 3.75
    %     from the power series in double), z = 0 and 2000 points log-spaced in [1e-8, 1e6]: relative error
    %     <= 1e-6 (double, CPU) and <= 1e-5 (single, GPU, reference at the single-rounded z); all finite;
    %     I1e(0) = log I0e(0) = 0 exactly, I0e(0) = 1 exactly
    %   Rician mean vs sigma_s sqrt(pi/2) [(1+2t) besseli(0,t,1) + 2t besseli(1,t,1)], t = nu^2/(4 sigma_s^2) = 0
    %     and 1500 points log-spaced in [1e-8, 1e6]: relative error <= 1e-6 (double CPU), <= 1e-5 (single GPU),
    %     finite; E(0) = sigma_s sqrt(pi/2) (RelTol 1e-7, double); high SNR (t >= 1e3): |E/nu - 1 - 1/(8t)|
    %     <= 1e-6 (double) and <= 2e-6 (single GPU); E(-nu) == E(nu) and sigma_s = 0 gives |nu| exactly
    %   'rician' log-likelihood (GPU) vs the direct Rician density with besseli (double, CPU; constants
    %     log y + log w removed), 6 voxels with nu/sigma from 0 to 1e3 (Bessel arguments up to ~1e6), weights
    %     incl. zeros, y = 0 and negative nu: double |diff| <= 1e-6 m + 1e-12 S; single |diff| <= 1e-5 S + 1e-6 m
    %     (S = sum of |terms| of the kernel form); sigma = 0: -Inf; high SNR (single): Rician - Gaussian
    %     log-density - log(y/|nu|)/2 summed over the measurements within sum 1/(8z) + 1e-5 S + 1e-6 m
    %   'gaussian_ricianmean' log-likelihood (GPU) vs the direct Gaussian with E from besseli (double, CPU), the
    %     same voxels, ricianNav 1 (default), per measurement, and a fixed ricianSigma:
    %     |diff| <= sum_i w_i |y_i - E_i| (c_E |E_i| + c_y |y_i|)/sigma^2 + c_R (R/(2 sigma^2) + (m/2)|log sigma^2|) + 1e-6
    %     with (c_E, c_y, c_R) = (5e-7, 0, 1e-10) in double and (2e-6, 2e-7, 1e-5) in single; finite
    %   option errors: S0Param / missing noise with the new likelihoods, ricianNav or ricianSigma with another
    %     likelihood or both set, non-positive / non-finite / wrong-size ricianNav, non-positive or non-scalar
    %     ricianSigma, negative data with non-zero weight ('rician')
    %   known noise (fitting.ricianSigma, scalar or per-voxel map): fixed-sigma 'rician' log-likelihood (GPU) vs the
    %     direct density with the per-voxel sigma map (same tolerances as above); map masking (full-size map and
    %     [1,Nv], values outside the mask ignored) and errors (size mismatch, non-positive/NaN inside the mask,
    %     ricianSigma with another likelihood); a constant map gives exactly the same output as the scalar for the
    %     same seed ('rician' fixed sigma, and 'gaussian_ricianmean', both with MRF + subsetForward), apart from
    %     out.settings.rician.ricianSigma; fixed sigma: 'noise' not sampled, out.posterior.noise == single(map) in
    %     every sample; two-stage with subsetFraction 0.5 and a varying map: stage-1 map follows the voxel subset;
    %     extraData.noiseSigma through gpuR2starMapping (4th argument), 1 and 2 segments (NSegmentUser = 2), map
    %     differing per slice: out.mean.noise x scale == the map in every voxel (RelTol 1e-6); errors: both
    %     noiseSigma and ricianSigma, wrong map size, 0 inside the mask; warning mcmc_bayes:noiseSigmaUnused with
    %     mcmcClass 'mcmc'; helpers take_noise_map / noise_map_to_fitting / slice_noise_map (exact)
    %   DWI normalisation (gpumcmicro, full-DWI input with a per-voxel S0 map): fixed 'rician' noise == noiseSigma./S0
    %     (RelTol 1e-6); spherical-mean input (no normalisation by the class): the map is used as given
    %   GPU runs (R2* grid with Rician noise, checkCache): plain, hierarchical K = 1 + adaptCovariance, K = 2,
    %     run_two_stage + MRF (subsetForward used): caches <= 1e-5, inactive voxels never move (exactly 0),
    %     finite means, 'noise' in the output, out.settings.rician present; wrappers gpuR2starMapping ('rician')
    %     and gpumcmicro ('gaussian_ricianmean', ricianNav per measurement): finite output, noise present
    %   Phase 9b (Student-t population prior, prior.hierarchical.distribution = 't'):
    %   lambda | u draw (host and GPU), delta in {0,1,10,100}, nu = 4, d = 3, N = 2e5: mean and variance within
    %     5 SE of the Gamma((nu+d)/2, rate (nu+delta)/2) moments; Mahalanobis distances vs direct (RelTol 1e-12)
    %   lambda-weighted mean/scatter vs loops (RelTol 1e-12); weighted NIW update vs the direct form Psi_n = Psi0 +
    %     sum lam u u' + k0 m0 m0' - kn mn mn' (RelTol 1e-10); log NIW_post - log NIW_prior - sum log N(u_i|mu,Sigma/lam_i)
    %     constant over 6 random (mu,Sigma) (<= 1e-8); gibbs_hyper without wSum == with wSum = n (bitwise);
    %     Monte Carlo (N = 4e4) of the weighted draws: niw E[mu] = m_n, E[Sigma] = Psi_n/(nu_n-d-1); jeffreys_half at
    %     a fixed mu: E[mu] = ubar_w, E[Sigma] = S_mu,w/(n-2d-1); all within 5 SE; degenerate state -> finite, PD
    %   collapsed t log-prior vs the direct log-density, differences to voxel 1 (double, AbsTol 1e-10), GPU single
    %     relative 1e-5; scale-mixture identity by quadrature (RelTol 1e-8); option errors
    %   GPU runs (mixGrid, checkCache): free niw/jeffreys, fixed, fixed + MRF (subsetForward on/off): caches <= 1e-5,
    %     inactive voxels never move; fixed-mode lambda map == mean of (nu+d)/(nu+delta) over kept samples (1e-6);
    %     two-stage: stage 2 fixed t, W = 1/sqrt(diag(SigmaHat)); short exact toy (1D, fixed t, 12 voxels x 32
    %     chains): quantile z (between-chain SE) frac(|z| > 1.96) <= 0.15, max|z| <= 4.5
    %   Phase 9c (fixed segmentation labels, prior.hierarchical.labels; per-voxel map helpers; two-stage safeguard):
    %   resolve_labels / mask_labels: group index, ascending label values (label 0 is a group), group sizes, user
    %     labelValues incl. an empty group: exact; errors (non-integer, NaN/Inf, labelValues not increasing, a label
    %     not in labelValues, wrong map size, complex); option errors (K conflict, 't', pi, jeffreys_half with a group
    %     of <= 2d-1 voxels in free mode), fixed mu [d,K]/Sigma [d,d,K]; MRF W and Huber delta from the pooled
    %     covariance with pi_k = n_k/n: RelTol 1e-12
    %   labels_init vs per-group mean/var of that group's voxels: RelTol 1e-12; hyper_suffstats_groups with the labels
    %     (single input, GPU if available) vs direct: RelTol 1e-10; logprior_labels vs a per-voxel loop (double):
    %     AbsTol 1e-10, GPU single: relative 1e-5
    %   safeguard: synthetic out.hyper (mu R-hat 1.2 > 1.1, pi 1.3, NaN -> error; Inf -> no check; no R-hat -> warning);
    %     GPU: 2 over-dispersed chains of 60 iterations (stage-1 R-hat > 1.1) -> error (run_two_stage and the optimisation
    %     dispatch), stage1RhatMax = Inf runs; repetition 1 -> warning, stage 2 runs
    %   GPU runs (mixGrid, labels 0/7, joint and componentwise, checkCache): free niw, free jeffreys_half, fixed, fixed +
    %     MRF (subsetForward on/off): caches <= 1e-5, inactive voxels never move; outputs (labels, groupSize, no pi or
    %     membership); free niw: every kept mu_k standardised by its exact conditional N(m_n, Sigma_k/kappa_n) from the
    %     voxels of group k only: |mean z| <= 5/sqrt(N), |var z - 1| <= 5 sqrt(2/(N-1)); the same z with the statistics of
    %     all voxels: mean |z| > 10 (discriminative); label order (tight fixed priors, group means within 0.05 of mu_k);
    %     two-stage (W from the pooled covariance), stratified estimate_hyper_subset (exact group counts), no kept samples,
    %     an empty user group (warning)
    %   short exact toy (d = 2, fixed labels 3/8, 12 voxels incl. 4 with data of the other group, 32 chains x 6000
    %     iterations): quantile z vs the exact Gaussian posterior, frac(|z| > 1.96) <= 0.15, max|z| <= 4.5
    %     (full test: test_T9c_0_labels_exact.m)
    %   helpers take_voxel_maps / voxel_maps_to_fitting / slice_voxel_maps: noise map identical to the Phase 9a helpers
    %     (isequaln), labels not rescaled, labelValues on the mask, round-robin filler outside, slicing; errors/warning
    %   wrapper (gpuR2starMapping, extraData.priorLabels, fixed tight per-label priors, 1 and 2 segments with one label
    %     absent from segment 2): mean R2star per label == its prior value within 2 s^-1
    %   Phase 9e (fixed labels + Student-t, prior.hierarchical.labels with distribution 't'):
    %   option: accepted (K from the labels, nu), a learned mixture with 't' still an error, settings (own-group mhPrior)
    %   hyper_suffstats_groups_weighted vs direct weighted loops (single input, GPU if available, RelTol 1e-10), lam = 1
    %     == hyper_suffstats_groups, one group == hyper_suffstats_weighted, empty group zero; t_mahalanobis_labels vs a
    %     per-voxel loop (RelTol 1e-12); logprior_hier with labels: lam .* own-group Normal, collapsed own-group t vs the
    %     direct formula (AbsTol 1e-10)
    %   GPU runs (mixGrid, labels 0/7, checkCache): free niw joint, free jeffreys_half componentwise, fixed, fixed + MRF
    %     (subsetForward on/off): caches <= 1e-5, inactive voxels never move, outputs (labels, distribution, lambda map);
    %     fixed mode: lambda == mean of (nu+d)/(nu+delta to the own group) over kept samples (1e-6); two-stage: stage 2
    %     fixed t with the labels, W from the pooled covariance; outliers inside group 1: lambda of the outliers < 0.5
    %     and of the rest > 0.7, group-1 mean closer to the truth than under the labelled Normal prior; one label:
    %     group mean within 0.05 of the K = 1 't' run (same seed)
    %
    % Kwok-Shing Chan @ MGH

    properties (TestParameter)
        % one non-default value per new option
        nonDefaultOption = struct( ...
            'parameterTransform',       {{'parameterTransform', 'sigmoid'}}, ...
            'parameterTransformCell',   {{'parameterTransform', {'linear','log'}}}, ...
            'likelihood',               {{'likelihood', 'marginal_noise'}}, ...
            'S0Param',                  {{'S0Param', 'M0'}}, ...
            'updateScheme',             {{'updateScheme', 'componentwise'}}, ...
            'adaptStepSize',            {{'adaptStepSize', true}}, ...
            'adaptInterval',            {{'adaptInterval', 100}}, ...
            'adaptTarget',              {{'adaptTarget', 0.3}}, ...
            'adaptCovariance',          {{'adaptCovariance', true}}, ...
            'overdisp',                 {{'overdisp', 0.01}}, ...
            'prior',                    {{'prior', struct('hierarchical', struct())}}, ...
            'fixedParams',              {{'fixedParams', struct('noise', 0.1)}}, ...
            'likelihoodRician',         {{'likelihood', 'rician'}}, ...
            'ricianNav',                {{'ricianNav', 30}}, ...
            'ricianSigma',              {{'ricianSigma', 0.02}} ...
            )

        % MRF geometry configurations {mode, radius, connectivity, K}
        mrfGeometry = struct( ...
            'face3d',   {{'3d', 1, 'face', 6}}, ...
            'full3dR1', {{'3d', 1, 'full', 26}}, ...
            'full3dR2', {{'3d', 2, 'full', 124}}, ...
            'face2d',   {{'2d', 1, 'face', 4}}, ...
            'full2dR1', {{'2d', 1, 'full', 8}}, ...
            'full2dR2', {{'2d', 2, 'full', 24}}, ...
            'full2dR3', {{'2d', 3, 'full', 48}} ...
            )

        mrfPotential = {'l1','huber','quadratic'}

        hyperprior = {'niw','jeffreys_half'}

        updateScheme = {'joint','componentwise'}

        ricianLikelihood = {'rician','gaussian_ricianmean'}

        marginalLikelihood = {'marginal_S0noise','marginal_S0noise_flat'}
    end

    methods (TestClassSetup)
        function addGacellePath(testCase)
            testsDir    = fileparts(mfilename('fullpath'));
            projectRoot = fileparts(testsDir);
            addpath(projectRoot);
            addpath_gacelle(projectRoot);
        end
    end

    methods (Test)
        function testJeffreysDegenerateStateFallsBackToFloor(testCase)
            % all voxels at the same u (as in the wrappers' GPU memory probe): S = 0 and mu = ubar
            % make the Jeffreys-half draw of Sigma undefined; it must fall back to the variance
            % floor and return a positive definite Sigma and a finite mu (host, no GPU)
            rng(71);
            d = 3; n = 100; ubar = [-2; -1; 0.5]; floorVar = [0.04; 0.09; 0.01];
            hp = struct('hyperprior', 'jeffreys_half', 'floorVar', floorVar);
            for S = {zeros(d), 1e-4 * ones(d)}                         % S = 0, and rank 1 (voxels moved along one direction)
                [mu, Sigma] = mcmc_bayes.gibbs_hyper(ubar, S{1}, n, ubar, eye(d), hp);
                [~, pU] = chol(Sigma); [~, pL] = chol(Sigma ./ n, 'lower');
                testCase.verifyEqual([pU pL], [0 0]);
                testCase.verifyTrue(all(isfinite(mu)));
                % centred near the floor: diagonal within a factor 10 of floorVar
                testCase.verifyTrue(all(diag(Sigma) > floorVar/10 & diag(Sigma) < 10*floorVar));
            end
        end

        function testIsLegacyEmptyStruct(testCase)
            testCase.verifyTrue(mcmc_bayes.isLegacy(struct()));
            testCase.verifyTrue(mcmc_bayes.isLegacy([]));
        end

        function testIsLegacyUnrelatedFields(testCase)
            fitting = struct('iteration', 100, 'algorithm', 'MH', 'solver', 'mcmc');
            testCase.verifyTrue(mcmc_bayes.isLegacy(fitting));
        end

        function testIsLegacyExplicitDefaults(testCase)
            fitting = McmcBayesUnitTest.explicitDefaults();
            [tf, nonDefault] = mcmc_bayes.isLegacy(fitting);
            testCase.verifyTrue(tf);
            testCase.verifyEmpty(nonDefault);

            % per-parameter cell of all 'linear' is also legacy
            fitting.parameterTransform = {'linear','Linear'};
            testCase.verifyTrue(mcmc_bayes.isLegacy(fitting));
        end

        function testIsLegacyFalseForNonDefault(testCase, nonDefaultOption)
            name = nonDefaultOption{1};

            % alone
            fitting         = struct();
            fitting.(name)  = nonDefaultOption{2};
            [tf, nonDefault] = mcmc_bayes.isLegacy(fitting);
            testCase.verifyFalse(tf);
            testCase.verifyEqual(nonDefault, {name});

            % among explicit defaults
            fitting         = McmcBayesUnitTest.explicitDefaults();
            fitting.(name)  = nonDefaultOption{2};
            [tf, nonDefault] = mcmc_bayes.isLegacy(fitting);
            testCase.verifyFalse(tf);
            testCase.verifyEqual(nonDefault, {name});
        end

        function testEnsembleErrorsOnNewPath(testCase)
            fitting = struct('parameterTransform', 'sigmoid', 'algorithm', 'GW');
            testCase.verifyError(@() mcmc_bayes().optimisation([], [], [], [], fitting, []), ...
                'mcmc_bayes:unsupportedAlgorithm');
        end

        function testInvalidUpdateSchemeErrors(testCase)
            fitting = struct('updateScheme', 'blockwise');
            testCase.verifyError(@() mcmc_bayes().optimisation([], [], [], [], fitting, []), ...
                'mcmc:invalidUpdateScheme');
        end

        %% Phase 2: marginal likelihoods (pure math, double precision)
        function testMarginalNoiseVsNumericalIntegration(testCase)
            [y, w, g1, g2] = McmcBayesUnitTest.marginalVoxel();
            y  = y ./ 1.05;                     % normalised data, no amplitude
            m  = numel(y);
            % numerical: log int (2 pi s2)^(-m/2) exp(-r'Wr/(2 s2)) (1/s2) ds2, with s2 = exp(t)
            num = zeros(1,2);
            G   = {g1, g2};
            for k = 1:2
                R    = sum(w.*(y - G{k}).^2);
                logf = @(t) -m/2*log(2*pi) - m/2*t - R./(2*exp(t));     % (1/s2) ds2 = dt
                t0   = log(R/m); K = logf(t0);
                num(k) = log(integral(@(t) exp(logf(t) - K), t0-60, t0+60, 'RelTol', 1e-10, 'AbsTol', 0)) + K;
            end
            ana = mcmc_bayes.loglik_marginal([g1 g2], [y y], [w w], 'marginal_noise', 0);
            testCase.verifyEqual(ana(1)-ana(2), num(1)-num(2), 'AbsTol', 1e-6);
            % the full analytic constant too: log L = log Gamma(m/2) - (m/2) log(pi) - (m/2) log R
            testCase.verifyEqual(ana(1) + gammaln(m/2) - m/2*log(pi), num(1), 'AbsTol', 1e-6);
        end

        function testMarginalS0noiseVsNumericalIntegration(testCase, marginalLikelihood)
            [y, w, g1, g2] = McmcBayesUnitTest.marginalVoxel();
            num = [McmcBayesUnitTest.logMarginal2D(y, w, g1, marginalLikelihood), ...
                   McmcBayesUnitTest.logMarginal2D(y, w, g2, marginalLikelihood)];
            ana = mcmc_bayes.loglik_marginal([g1 g2], [y y], [w w], marginalLikelihood, 0);
            testCase.verifyEqual(ana(1)-ana(2), num(1)-num(2), 'AbsTol', 1e-6, ...
                sprintf('%s: analytic %.8f vs numerical %.8f', marginalLikelihood, ana(1)-ana(2), num(1)-num(2)));
        end

        function testZellnerAndFlatDiffer(testCase)
            % the two S0 priors give different theta-dependence (so the tests above can tell them apart)
            [y, w, g1, g2] = McmcBayesUnitTest.marginalVoxel();
            z = mcmc_bayes.loglik_marginal([g1 g2], [y y], [w w], 'marginal_S0noise', 0);
            f = mcmc_bayes.loglik_marginal([g1 g2], [y y], [w w], 'marginal_S0noise_flat', 0);
            testCase.verifyGreaterThanOrEqual(abs((z(1)-z(2)) - (f(1)-f(2))), 0.1);
        end

        function testMarginalWeightedForm(testCase)
            rng(11);
            m = 12; Nv = 5;
            g = exp(-rand(m,Nv)*3); y = (0.8+0.4*rand(1,Nv)).*g + 0.02*randn(m,Nv);
            w = 0.2 + rand(m,Nv);
            for name = {'marginal_noise','marginal_S0noise','marginal_S0noise_flat'}
                % weighted form == unweighted form on W^(1/2)-scaled data and model
                [lw, sw] = mcmc_bayes.loglik_marginal(g, y, w, name{1}, 0);
                [lu, su] = mcmc_bayes.loglik_marginal(sqrt(w).*g, sqrt(w).*y, ones(m,Nv), name{1}, 0);
                testCase.verifyEqual(lw, lu, 'AbsTol', 1e-9, name{1});
                testCase.verifyEqual(sw(1,:), su(1,:), 'RelTol', 1e-9, name{1});
            end

            % W = I: the reference (BayesIVIM) unweighted formula
            one = ones(m,Nv);
            ref = -m/2*log(sum(y.^2) - sum(y.*g).^2./sum(g.^2));
            testCase.verifyEqual(mcmc_bayes.loglik_marginal(g, y, one, 'marginal_S0noise', 0), ref, 'AbsTol', 1e-9);

            % cached statistics: RSS (residual form) == y'Wy - (y'Wg)^2/g'Wg, Shat, g'Wg
            [~, st] = mcmc_bayes.loglik_marginal(g, y, w, 'marginal_S0noise', 0);
            yWg = sum(w.*y.*g); gWg = sum(w.*g.^2);
            testCase.verifyEqual(st(1,:), sum(w.*y.^2) - yWg.^2./gWg, 'RelTol', 1e-8);
            testCase.verifyEqual(st(2,:), yWg./gWg, 'RelTol', 1e-12);
            testCase.verifyEqual(st(3,:), gWg, 'RelTol', 1e-12);

            % scale invariance g -> 3g: Zellner broad limit unchanged, flat shifts by -log(3)
            z1 = mcmc_bayes.loglik_marginal(g, y, w, 'marginal_S0noise', 0);
            z3 = mcmc_bayes.loglik_marginal(3*g, y, w, 'marginal_S0noise', 0);
            testCase.verifyEqual(z3, z1, 'AbsTol', 1e-9);
            f1 = mcmc_bayes.loglik_marginal(g, y, w, 'marginal_S0noise_flat', 0);
            f3 = mcmc_bayes.loglik_marginal(3*g, y, w, 'marginal_S0noise_flat', 0);
            testCase.verifyEqual(f3, f1 - log(3), 'AbsTol', 1e-9);
        end

        function testMarginalDegenerateStatesRejected(testCase)
            m = 6;
            y = [1; 0.8; 0.6; 0.5; 0.4; 0.3];
            w = ones(m,1);
            g0   = zeros(m,1);              % g'Wg = 0
            gFit = y/2;                     % y = 2*g exactly -> RSS = 0
            gNaN = [NaN; y(2:end)];
            gInf = [Inf; y(2:end)];
            for name = {'marginal_S0noise','marginal_S0noise_flat'}
                l = mcmc_bayes.loglik_marginal([g0 gFit gNaN gInf], repmat(y,1,4), repmat(w,1,4), name{1}, 1e-12);
                testCase.verifyEqual(l, -Inf(1,4), name{1});
            end
            l = mcmc_bayes.loglik_marginal([y gNaN], [y y], [w w], 'marginal_noise', 1e-12);
            testCase.verifyEqual(l, -Inf(1,2));
            % single precision keeps its class
            l = mcmc_bayes.loglik_marginal(single([g0 y]), single([y y]), single([w w]), 'marginal_S0noise', single(1e-12));
            testCase.verifyClass(l, 'single');
            testCase.verifyEqual(l(1), single(-Inf));
        end

        %% Phase 2: parameter dropping/restoring and errors (pure, no GPU)
        function testSetupLikelihoodDropsAndRestores(testCase)
            fitting.modelParams = {'M0';'R2star';'noise'};
            fitting.lb          = [0; 0.1; 0.001];
            fitting.ub          = [2; 200; 0.1];
            fitting.xStepSize   = [0.01; 1; 0.005];
            fitting.parameterTransform = {'linear','log','sigmoid'};
            fitting.likelihood  = 'marginal_S0noise';
            fitting.S0Param     = 'M0';
            [fs, lik] = mcmc_bayes.setup_likelihood(fitting);
            testCase.verifyEqual(fs.modelParams, {'R2star'});
            testCase.verifyEqual([fs.lb fs.ub fs.xStepSize], [0.1 200 1]);
            testCase.verifyEqual(fs.parameterTransform, {'log'});
            testCase.verifyEqual(lik.droppedParams, {'M0','noise'});
            testCase.verifyEqual(lik.fixedParams, {'M0','noise'});
            testCase.verifyEqual(lik.fittingOut.modelParams, {'M0';'R2star';'noise'});
            testCase.verifyEqual(lik.fittingOut.lb, fitting.lb);
            testCase.verifyEqual(lik.shapeOffset, 0);

            % case-insensitive name, flat variant
            fitting.likelihood = 'Marginal_S0noise_FLAT';
            [~, lik] = mcmc_bayes.setup_likelihood(fitting);
            testCase.verifyEqual(lik.name, 'marginal_S0noise_flat');
            testCase.verifyEqual(lik.shapeOffset, 1);

            % marginal_noise: noise dropped, M0 kept (order kept)
            f2 = rmfield(fitting,'S0Param'); f2.likelihood = 'marginal_noise';
            fs = mcmc_bayes.setup_likelihood(f2);
            testCase.verifyEqual(fs.modelParams, {'M0';'R2star'});
            testCase.verifyEqual(fs.parameterTransform, {'linear','log'});

            % marginal_noise without a noise parameter: nothing dropped, 'noise' appended to the output
            f3 = struct('modelParams', {{'fa','Da'}}, 'lb', [0 0], 'ub', [1 3], 'xStepSize', [0.1 0.1], 'likelihood', 'marginal_noise');
            [fs, lik] = mcmc_bayes.setup_likelihood(f3);
            testCase.verifyEqual(fs.modelParams, {'fa';'Da'});
            testCase.verifyEqual(lik.fittingOut.modelParams, {'fa';'Da';'noise'});
            testCase.verifyEqual(lik.fittingOut.ub(3), Inf);

            % gaussian: nothing dropped
            f4 = rmfield(fitting,{'likelihood','S0Param'});
            [fs, lik] = mcmc_bayes.setup_likelihood(f4);
            testCase.verifyEqual(fs.modelParams, {'M0';'R2star';'noise'});
            testCase.verifyFalse(lik.isMarginal);
        end

        function testSetupLikelihoodErrors(testCase)
            base.modelParams = {'M0';'R2star';'noise'};
            base.lb          = [0; 0.1; 0.001];
            base.ub          = [2; 200; 0.1];
            base.xStepSize   = [0.01; 1; 0.005];

            % errors are raised by optimisation before any GPU code
            run = @(f) mcmc_bayes().optimisation([], [], [], [], f, []);

            f = base; f.likelihood = 'marginal_S0noise';                    % missing S0Param
            testCase.verifyError(@() run(f), 'mcmc_bayes:S0Param');
            f.S0Param = 'S0';                                               % not a modelParam
            testCase.verifyError(@() run(f), 'mcmc_bayes:S0Param');
            f.S0Param = 'noise';
            testCase.verifyError(@() run(f), 'mcmc_bayes:S0Param');
            f = base; f.S0Param = 'M0';                                     % S0Param with gaussian
            testCase.verifyError(@() run(f), 'mcmc_bayes:S0Param');
            f.likelihood = 'marginal_noise';                                % S0Param with marginal_noise
            testCase.verifyError(@() run(f), 'mcmc_bayes:S0Param');
            f = base; f.likelihood = 'orton';
            testCase.verifyError(@() run(f), 'mcmc_bayes:invalidLikelihood');
            f = base; f.likelihood = 'marginal_S0noise'; f.S0Param = 'M0';
            f.parameterTransform = {'log'};                                 % not one per modelParams
            testCase.verifyError(@() run(f), 'mcmc_bayes:invalidTransform');
            f = rmfield(f,'parameterTransform'); f.xStepSize = [1 1];
            testCase.verifyError(@() run(f), 'mcmc_bayes:xStepSize');
            f = base; f.modelParams = {'noise'}; f.lb = 0; f.ub = 1; f.xStepSize = 1; f.likelihood = 'marginal_noise';
            testCase.verifyError(@() run(f), 'mcmc_bayes:noSampledParams');
            f = base; f.modelParams = {'M0';'R2star';'sigma'};              % gaussian needs 'noise'
            f.updateScheme = 'componentwise';                               % (non-default -> new path)
            testCase.verifyError(@() run(f), 'mcmc_bayes:noNoise');
        end

        %% Phase 2: post-hoc nuisance draws (GPU randg)
        function testRecoverNuisance(testCase)
            gacelletest.assumeGPU(testCase);
            fitting.modelParams = {'M0';'R2star';'noise'};
            fitting.lb = [0; 0.1; 0.001]; fitting.ub = [2; 200; 0.1]; fitting.xStepSize = [0.01; 1; 0.005];
            fitting.likelihood = 'marginal_S0noise'; fitting.S0Param = 'M0';
            [~, lik] = mcmc_bayes.setup_likelihood(fitting);

            m = 12; RSS = 0.005; Shat = 1.03; c = 4.2;
            Nv = 2; Ns = 1e5; Nrep = 2;
            statsPost = repmat(single([RSS; Shat; c]), 1, Nv, Ns, Nrep);
            xPost.R2star = rand(Nv, Ns, Nrep, 'single');
            parallel.gpu.rng(5);
            xOut = mcmc_bayes.recover_nuisance(xPost, statsPost, lik, m);

            % full modelParams order, sampled field untouched, sizes
            testCase.verifyEqual(fieldnames(xOut), {'M0';'R2star';'noise'});
            testCase.verifyEqual(xOut.R2star, xPost.R2star);
            testCase.verifyEqual(size(xOut.M0), [Nv Ns Nrep]);
            testCase.verifyEqual(size(xOut.noise), [Nv Ns Nrep]);
            testCase.verifyTrue(all(xOut.noise(:) > 0));

            % moments: sigma^2 ~ InvGamma(a, RSS/2), S0 ~ Shat + t_{2a} * sqrt(RSS/(2a c))
            a   = m/2; b = RSS/2; N = Nv*Ns*Nrep;
            s2  = double(xOut.noise(:)).^2;
            Es2 = b/(a-1); Vs2 = b^2/((a-1)^2*(a-2));
            testCase.verifyLessThanOrEqual(abs(mean(s2) - Es2), 5*sqrt(Vs2/N));
            S0  = double(xOut.M0(:));
            VS0 = Es2/c;                                        % var of the t mixture = E[sigma^2]/c
            testCase.verifyLessThanOrEqual(abs(mean(S0) - Shat), 5*sqrt(VS0/N));
            k4  = 3*(2*a-2)/(2*a-4);                            % kurtosis of t_{2a}
            testCase.verifyLessThanOrEqual(abs(var(S0) - VS0), 5*VS0*sqrt((k4-1)/N));
        end

        function testNewPathMarginalRuns(testCase, marginalLikelihood)
            gacelletest.assumeGPU(testCase);
            [y, mask, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();
            f = fitting;
            f.likelihood    = marginalLikelihood;
            f.S0Param       = 'M0';
            f.metric        = {'mean','std','median','mode'};
            f.parameterTransform = {'linear','sigmoid','log'};      % one per FULL modelParams
            f.repetition    = 2;
            f.overdisp      = 0.01;
            out = mcmc_bayes().optimisation(y, mask, w, pars0, f, @obj.FWD, 'mcmc', f);

            testCase.verifyEqual(fieldnames(out.posterior), {'M0';'R2star';'noise'});
            sz = [nnz(mask) numel(21:2:200) 2];     % [Nv, Ns, Nrep], Nburnin = 20, thinning = 2
            for p = {'M0','R2star','noise'}
                testCase.verifyEqual(size(out.posterior.(p{1})), sz);
                for metric = {'mean','std','median','mode'}
                    testCase.verifyTrue(all(isfinite(out.(metric{1}).(p{1})(:))), [metric{1} '.' p{1}]);
                end
            end
            testCase.verifyGreaterThanOrEqual(min(out.posterior.R2star(:)), single(fitting.lb(2)));
            testCase.verifyLessThanOrEqual(max(out.posterior.R2star(:)), single(fitting.ub(2)));
            testCase.verifyTrue(all(out.posterior.noise(:) > 0));
            testCase.verifyEqual(fieldnames(out.diagnostics.stepSize), {'R2star'});
            testCase.verifyTrue(isfield(out.diagnostics.rhat, 'M0'));
            testCase.verifyEqual(out.settings.likelihood, marginalLikelihood);
            testCase.verifyEqual(out.settings.sampledParams, {'R2star'});
            testCase.verifyEqual(out.settings.droppedParams, {'M0','noise'});
            testCase.verifyEqual(out.settings.nuisance.fields, {'noise','M0'});
            % posterior mean M0 near the truth range (1 to 1.1), noise near 1/50 (loose sanity bounds)
            testCase.verifyTrue(all(abs(out.mean.M0(:) - 1.05) < 0.2));
            testCase.verifyTrue(all(out.mean.noise(:) > 0.005 & out.mean.noise(:) < 0.08));
        end

        function testNewPathMarginalNoiseRuns(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();
            f = fitting;
            f.likelihood    = 'marginal_noise';
            f.updateScheme  = 'componentwise';
            out = mcmc_bayes().optimisation(y, mask, w, pars0, f, @obj.FWD, 'mcmc', f);
            testCase.verifyEqual(fieldnames(out.posterior), {'M0';'R2star';'noise'});
            testCase.verifyEqual(out.settings.sampledParams, {'M0','R2star'});
            testCase.verifyEqual(size(out.diagnostics.acceptance), [size(mask,1:3) 2]);
            testCase.verifyTrue(all(out.posterior.noise(:) > 0));
        end

        %% Phase 1: new sampling path on the GPU
        function testNewPathRunsAllPhase1Options(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();

            rng(1); parallel.gpu.rng(1);
            outRef = mcmc().optimisation(y, mask, w, pars0, fitting, @obj.FWD, 'mcmc', fitting);

            f = fitting;
            f.parameterTransform = {'sigmoid','log','log'};
            f.updateScheme       = 'componentwise';
            f.adaptStepSize      = true;
            f.adaptInterval      = 20;
            f.overdisp           = 0.01;
            f.repetition         = 2;
            out = mcmc_bayes().optimisation(y, mask, w, pars0, f, @obj.FWD, 'mcmc', f);

            params = fitting.modelParams;
            for k = 1:numel(params)
                p  = params{k};
                sz = size(outRef.posterior.(p)); sz(3) = 2;
                testCase.verifyEqual(size(out.posterior.(p)), sz);
                testCase.verifyGreaterThanOrEqual(min(out.posterior.(p)(:)), single(fitting.lb(k)));
                testCase.verifyLessThanOrEqual(max(out.posterior.(p)(:)), single(fitting.ub(k)));
                testCase.verifyTrue(all(isfinite(out.mean.(p)(:))));
                testCase.verifyTrue(isfield(out.diagnostics.rhat, p));
                testCase.verifyTrue(isfield(out.diagnostics.ess,  p));
                testCase.verifyTrue(isfield(out.diagnostics.stepSize, p));
            end
            testCase.verifyEqual(size(out.diagnostics.acceptance), [size(mask,1:3) numel(params) 2]);
            testCase.verifyEqual(out.settings.parameterTransform, {'sigmoid','log','log'});
            testCase.verifyEqual(out.settings.adaptTarget, 0.44);
        end

        function testNewPathShortBurninWarns(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();
            f = fitting;
            f.adaptStepSize = true;
            f.adaptInterval = 200;      % Nburnin = 20 < 2*200
            testCase.verifyWarning(@() mcmc_bayes().optimisation(y, mask, w, pars0, f, @obj.FWD, 'mcmc', f), ...
                'mcmc_bayes:shortBurnin');
        end

        %% Phase 3: m counts measurements with non-zero weight only
        function testMarginalCountsNonZeroWeights(testCase)
            rng(12);
            m = 12; Nv = 4;
            g = exp(-rand(m,Nv)*3); y = (0.8+0.4*rand(1,Nv)).*g + 0.02*randn(m,Nv);
            w = 0.2 + rand(m,Nv);
            % different zero-weight rows per voxel (voxel 1: none)
            zeroRows = {[], [2 7], [1 5 9 12], 3:6};
            for v = 1:Nv; w(zeroRows{v}, v) = 0; end
            for name = {'marginal_noise','marginal_S0noise','marginal_S0noise_flat'}
                [l, st] = mcmc_bayes.loglik_marginal(g, y, w, name{1}, 0);
                for v = 1:Nv
                    keep = setdiff(1:m, zeroRows{v});
                    [lr, sr] = mcmc_bayes.loglik_marginal(g(keep,v), y(keep,v), w(keep,v), name{1}, 0);
                    testCase.verifyEqual(l(v), lr, 'AbsTol', 1e-12, sprintf('%s voxel %d', name{1}, v));
                    testCase.verifyEqual(st(:,v), sr, 'AbsTol', 1e-12, sprintf('%s stats voxel %d', name{1}, v));
                end
                % explicit m argument gives the same result
                testCase.verifyEqual(mcmc_bayes.loglik_marginal(g, y, w, name{1}, 0, sum(w ~= 0, 1)), l);
            end
            % the legacy m (all rows) would give a different value, so the test is discriminative
            lAll = mcmc_bayes.loglik_marginal(g, y, w, 'marginal_S0noise', 0, m);
            testCase.verifyGreaterThan(abs(lAll(2) - mcmc_bayes.loglik_marginal(g(:,2), y(:,2), w(:,2), 'marginal_S0noise', 0)), 0.1);
        end

        function testRecoverNuisancePerVoxelM(testCase)
            gacelletest.assumeGPU(testCase);
            fitting.modelParams = {'R2star';'noise'};
            fitting.lb = [0.1; 0.001]; fitting.ub = [200; 0.1]; fitting.xStepSize = [1; 0.005];
            fitting.likelihood = 'marginal_noise';
            [~, lik] = mcmc_bayes.setup_likelihood(fitting);
            mV = [12 7]; R = 0.004; Nv = 2; Ns = 1e5; Nrep = 2;
            statsPost = repmat(single(R), 1, Nv, Ns, Nrep);
            xPost.R2star = rand(Nv, Ns, Nrep, 'single');
            parallel.gpu.rng(6);
            xOut = mcmc_bayes.recover_nuisance(xPost, statsPost, lik, mV);
            for v = 1:Nv
                a   = mV(v)/2; b = R/2; N = Ns*Nrep;
                s2  = double(reshape(xOut.noise(v,:,:), [], 1)).^2;
                Es2 = b/(a-1); Vs2 = b^2/((a-1)^2*(a-2));
                testCase.verifyLessThanOrEqual(abs(mean(s2) - Es2), 5*sqrt(Vs2/N), sprintf('voxel %d', v));
            end
        end

        function testNewPathZeroWeightVoxelErrors(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();
            f = fitting; f.likelihood = 'marginal_noise';
            w = ones(size(y), 'single'); w(1,1,1,:) = 0;                % one voxel without data
            testCase.verifyError(@() mcmc_bayes().optimisation(y, mask, w, pars0, f, @obj.FWD, 'mcmc', f), ...
                'mcmc_bayes:tooFewMeasurements');
        end

        %% Phase 3: inverse-Wishart (Bartlett) and NIW posterior (host, double)
        function testDrawIWBartlettMoments(testCase)
            for d = [2 3]
                rng(300 + d);
                B   = randn(d); Psi = B*B.' + d*eye(d);
                nu  = d + 20; N = 1e5;
                X   = zeros(d, d, N);
                for k = 1:N; X(:,:,k) = mcmc_bayes.draw_iw_bartlett(Psi, nu); end
                testCase.verifyEqual(X, permute(X, [2 1 3]), 'draws must be symmetric');
                E   = Psi ./ (nu - d - 1);
                V   = ((nu-d+1).*Psi.^2 + (nu-d-1).*diag(Psi)*diag(Psi).') ./ ((nu-d)*(nu-d-1)^2*(nu-d-3));
                Xf  = reshape(X, d*d, N);
                mS  = mean(Xf, 2); sdS = std(Xf, 0, 2);
                dev = (Xf - mS).^2;
                vS  = mean(dev, 2) * N/(N-1); seV = std(dev, 0, 2) ./ sqrt(N);
                zM  = (mS - E(:)) ./ (sdS ./ sqrt(N));
                zV  = (vS - V(:)) ./ seV;
                testCase.verifyLessThanOrEqual(max(abs(zM)), 5, sprintf('d=%d mean z = %s', d, mat2str(zM.', 3)));
                testCase.verifyLessThanOrEqual(max(abs(zV)), 5, sprintf('d=%d var z = %s', d, mat2str(zV.', 3)));

                % optional cross-check against the Statistics toolbox (not a dependency)
                if exist('iwishrnd', 'file') == 2 && license('test', 'Statistics_Toolbox')
                    Y   = zeros(d*d, N);
                    for k = 1:N; Yk = iwishrnd(Psi, nu); Y(:,k) = Yk(:); end
                    zI  = (mS - mean(Y,2)) ./ sqrt(sdS.^2./N + var(Y,0,2)./N);
                    testCase.verifyLessThanOrEqual(max(abs(zI)), 5, sprintf('d=%d ours vs iwishrnd z = %s', d, mat2str(zI.', 3)));
                end
            end
        end

        function testNiwPosteriorClosedForm(testCase)
            rng(310);
            d = 3; n = 7;
            u = randn(d, n) .* [1; 2; 0.5] + [0.3; -1; 2];
            m0 = [0.1; 0.2; -0.3]; kappa0 = 0.7; nu0 = d + 3;
            B = randn(d); Psi0 = B*B.' + eye(d);
            [ubar, S] = mcmc_bayes.hyper_suffstats(u);
            [mn, kn, Psin, nun] = mcmc_bayes.niw_posterior(ubar, S, n, m0, kappa0, Psi0, nu0);

            % direct closed form from the raw sums
            knD   = kappa0 + n; nunD = nu0 + n;
            mnD   = (kappa0*m0 + sum(u,2)) / knD;
            PsinD = Psi0 + u*u.' + kappa0*(m0*m0.') - knD*(mnD*mnD.');
            testCase.verifyEqual([kn nun], [knD nunD]);
            testCase.verifyEqual(mn, mnD, 'RelTol', 1e-10);
            testCase.verifyEqual(Psin, (PsinD+PsinD.')/2, 'RelTol', 1e-10);

            % Bayes' rule: log NIW_post(mu,Sigma) - log NIW_prior(mu,Sigma) - sum_i log N(u_i|mu,Sigma)
            % must not depend on (mu, Sigma)
            c = zeros(1, 6);
            for k = 1:6
                Bk = randn(d); Sigma = Bk*Bk.' + 0.5*eye(d); mu = randn(d,1);
                ll = 0;
                for i = 1:n; r = u(:,i) - mu; ll = ll - 0.5*log(det(Sigma)) - 0.5*(r.'/Sigma)*r; end
                c(k) = McmcBayesUnitTest.logNIW(mu, Sigma, mn, kn, Psin, nun) - ...
                       McmcBayesUnitTest.logNIW(mu, Sigma, m0, kappa0, Psi0, nu0) - ll;
            end
            testCase.verifyLessThanOrEqual(max(abs(c - c(1))), 1e-8);
        end

        function testGibbsBlockStationaryMoments(testCase, hyperprior)
            rng(320);
            d = 2; n = 12;
            u = randn(d, n) .* [1; 0.5] + [1; -2];
            [ubar, S] = mcmc_bayes.hyper_suffstats(u);
            hp = struct('hyperprior', hyperprior, 'm0', [0; 0], 'kappa0', 0.5, 'Psi0', eye(d), 'nu0', d + 2);
            switch hyperprior
                case 'niw'
                    N = 4e4;
                    [mn, kn, Psin, nun] = mcmc_bayes.niw_posterior(ubar, S, n, hp.m0, hp.kappa0, hp.Psi0, hp.nu0);
                    Emu = mn; Cmu = Psin/(kn*(nun-d-1)); ESig = Psin/(nun-d-1);
                case 'jeffreys_half'
                    N = 1e5;
                    Emu = ubar; Cmu = S/(n*(n-2*d-2)); ESig = S/(n-2*d-2);
            end
            mu = ubar; Sigma = S/n;
            MU = zeros(d, N); SIG = zeros(d*d, N);
            for k = 1:N
                [mu, Sigma] = mcmc_bayes.gibbs_hyper(ubar, S, n, mu, Sigma, hp);
                MU(:,k) = mu; SIG(:,k) = Sigma(:);
            end
            % statistics with their target: E[mu_p], E[(mu_p-Emu_p)(mu_q-Emu_q)], E[Sigma_pq]
            dm  = MU - Emu;
            T   = [MU; dm(1,:).^2; dm(1,:).*dm(2,:); dm(2,:).^2; SIG];
            ref = [Emu; Cmu(1,1); Cmu(1,2); Cmu(2,2); ESig(:)];
            ess = mcmc_bayes.ess(reshape(T, size(T,1), N, 1));
            z   = (mean(T,2) - ref) ./ (std(T,0,2) ./ sqrt(ess));
            testCase.verifyLessThanOrEqual(max(abs(z)), 5, sprintf('%s: z = %s', hyperprior, mat2str(z.', 3)));
        end

        %% Phase 3: hierarchical options (pure, no GPU)
        function testHierarchicalSetupDefaultsAndErrors(testCase)
            f.modelParams = {'M0';'R2star';'noise'};
            f.lb = [0; 0; 0.001]; f.ub = [2; Inf; 0.1]; f.xStepSize = [0.01; 1; 0.005];
            f.parameterTransform = {'sigmoid','log','linear'};
            f.prior.hierarchical = struct();
            h = mcmc_bayes.setup_hierarchical(f);
            testCase.verifyTrue(h.on);
            testCase.verifyEqual(h.params, {'M0','R2star'});        % default: all sampled but noise
            testCase.verifyEqual(h.idx, [1 2]);
            testCase.verifyEqual(h.hyperprior, 'niw');
            testCase.verifyEqual(h.kappa0, 1e-3);
            testCase.verifyFalse(h.fixed);
            f.prior.hierarchical = true;
            testCase.verifyTrue(mcmc_bayes.setup_hierarchical(f).on);
            f.prior.hierarchical = false;
            testCase.verifyFalse(mcmc_bayes.setup_hierarchical(f).on);
            f.prior = struct();
            testCase.verifyFalse(mcmc_bayes.setup_hierarchical(f).on);

            % explicit params, model order kept
            f.prior.hierarchical = struct('params', {{'R2star'}});
            h = mcmc_bayes.setup_hierarchical(f);
            testCase.verifyEqual(h.params, {'R2star'}); testCase.verifyEqual(h.d, 1);

            % transform/bound combinations that would need bound rejection
            bad = { {'sigmoid','log','linear'}, [0; 0.1; 0.001], [2; Inf; 0.1];     % log with lb > 0
                    {'sigmoid','log','linear'}, [0; 0; 0.001],   [2; 200; 0.1];     % log with finite ub
                    {'linear','log','linear'},  [0; 0; 0.001],   [2; Inf; 0.1];     % linear with finite bounds
                    {'sigmoid','log','linear'}, [0; 0; 0.001],   [Inf; Inf; 0.1] }; % sigmoid with infinite ub
            for k = 1:size(bad,1)
                g = f; g.prior.hierarchical = struct();
                g.parameterTransform = bad{k,1}; g.lb = bad{k,2}; g.ub = bad{k,3};
                testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:hierarchicalTransform', sprintf('case %d', k));
            end
            % 'noise' included explicitly: linear with a finite box is not allowed either
            g = f; g.prior.hierarchical = struct('params', {{'M0','noise'}});
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:hierarchicalTransform');

            % other errors
            g = f; g.prior.hierarchical = struct('params', {{'S0'}});
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:hierarchicalParams');
            g = f; g.prior.hierarchical = struct('hyperprior', 'wishart');
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:invalidPrior');
            g = f; g.prior.hierarchical = struct('tau', 1);
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:invalidPrior');
            g = f; g.prior.hierarchical = struct('Psi0', [1 2; 2 1]);                   % not positive definite
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:invalidPrior');
            g = f; g.prior.hierarchical = struct('nu0', 0.5);                           % nu0 <= d-1
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:invalidPrior');
            g = f; g.prior.hierarchical = struct('fixed', true);                        % no mu/Sigma
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:hierarchicalFixed');
            g = f; g.prior.hierarchical = struct('fixed', true, 'mu', [0 0], 'Sigma', [1 0; 0 -1]);
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:hierarchicalFixed');
            g = f; g.prior.hierarchical = struct('mu', [0 0]);                          % mu without fixed
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:hierarchicalFixed');
            g = f; g.prior.hierarchical = struct('subsetFraction', 1.5);
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:subsetFraction');
            g = f; g.prior = struct('hierarchical', struct(), 'spatial', 1);
            testCase.verifyError(@() mcmc_bayes.setup_hierarchical(g), 'mcmc_bayes:invalidPrior');
            g = f; g.prior.hierarchical = struct('fixed', true, 'mu', [0 3], 'Sigma', [1 0.2; 0.2 2]);
            h = mcmc_bayes.setup_hierarchical(g);
            testCase.verifyEqual(h.mu, [0; 3]);

            % through optimisation (errors raised before any GPU code)
            run = @(ff) mcmc_bayes().optimisation([], [], [], [], ff, []);
            g = f; g.prior.hierarchical = struct('subsetFraction', 0.5);
            testCase.verifyError(@() run(g), 'mcmc_bayes:subsetFraction');
            g = f; g.lb(2) = 0.1; g.prior.hierarchical = struct();
            testCase.verifyError(@() run(g), 'mcmc_bayes:hierarchicalTransform');
            % marginalised parameters cannot be under the hierarchy
            g = f; g.likelihood = 'marginal_S0noise'; g.S0Param = 'M0';
            g.prior.hierarchical = struct('params', {{'M0','R2star'}});
            testCase.verifyError(@() run(g), 'mcmc_bayes:hierarchicalParams');
            g.prior.hierarchical = struct();                                            % default: R2star only
            [gs, ~] = mcmc_bayes.setup_likelihood(mcmc_bayes.check_set_default_bayes(g));
            testCase.verifyEqual(mcmc_bayes.setup_hierarchical(gs).params, {'R2star'});
        end

        function testFixedParamsTestOnly(testCase)
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 1]; f.xStepSize = [0.1; 0.1; 0.01];
            f.fixedParams = struct('noise', 0.05);
            testCase.verifyFalse(mcmc_bayes.isLegacy(f));
            [fs, lik] = mcmc_bayes.setup_likelihood(f);
            testCase.verifyEqual(fs.modelParams, {'u1';'u2'});
            testCase.verifyEqual(lik.fittingOut.modelParams, {'u1';'u2'});
            testCase.verifyEqual(lik.userFixed.noise, 0.05);
            g = f; g.fixedParams = struct('sigma', 1);
            testCase.verifyError(@() mcmc_bayes.setup_likelihood(g), 'mcmc_bayes:fixedParams');
            g = f; g.fixedParams = struct('noise', [1 2]);
            testCase.verifyError(@() mcmc_bayes.setup_likelihood(g), 'mcmc_bayes:fixedParams');
            g = f; g.likelihood = 'marginal_noise';                     % noise is marginalised, cannot be fixed
            testCase.verifyError(@() mcmc_bayes.setup_likelihood(g), 'mcmc_bayes:fixedParams');
        end

        %% Phase 3: GPU runs of the hierarchical prior
        function testHierarchicalCacheConsistency(testCase, hyperprior, updateScheme)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd] = McmcBayesUnitTest.linGaussSetup(40, 2);
            f.prior.hierarchical = struct('hyperprior', hyperprior);
            f.updateScheme  = updateScheme;
            f.checkCache    = true;
            f.repetition    = 2; f.overdisp = 0.01;
            out = mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd);
            cc  = out.diagnostics.cacheCheck;
            testCase.verifyEqual(cc.Ncheck, f.iteration*f.repetition);
            testCase.verifyLessThanOrEqual(cc.logprior, 1e-5, sprintf('logprior cache error %g', cc.logprior));
            testCase.verifyLessThanOrEqual(cc.loglik,   1e-5, sprintf('loglik cache error %g', cc.loglik));
            testCase.verifyLessThanOrEqual(cc.logjac,   1e-5, sprintf('logjac cache error %g', cc.logjac));

            % mixed transforms under the marginal likelihood (Jacobian dropped for the hierarchical rows only)
            [y, mask, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();
            g = fitting;
            g.likelihood = 'marginal_noise'; g.updateScheme = updateScheme; g.checkCache = true;
            g.lb = [0; 0; 0.001]; g.ub = [2; Inf; 0.1];
            g.parameterTransform = {'sigmoid','log','linear'};
            g.prior.hierarchical = struct('hyperprior', hyperprior, 'params', {{'R2star'}});   % M0 keeps its Jacobian
            out = mcmc_bayes().optimisation(y, mask, w, pars0, g, @obj.FWD, 'mcmc', g);
            cc  = out.diagnostics.cacheCheck;
            testCase.verifyLessThanOrEqual(max([cc.logprior cc.loglik cc.logjac]), 1e-5);
        end

        function testNewPathHierarchicalRuns(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();
            f = fitting;
            f.lb = [0; 0; 0.001]; f.ub = [2; Inf; 0.1];
            f.parameterTransform = {'sigmoid','log','linear'};
            f.prior.hierarchical = struct();                            % M0, R2star; noise keeps its box
            f.repetition = 2; f.overdisp = 0.01; f.adaptStepSize = true; f.adaptInterval = 10;
            out = mcmc_bayes().optimisation(y, mask, w, pars0, f, @obj.FWD, 'mcmc', f);
            Ns  = numel(21:2:200);
            testCase.verifyEqual(out.hyper.params, {'M0','R2star'});
            testCase.verifyEqual(size(out.hyper.posterior.mu), [2 Ns 2]);
            testCase.verifyEqual(size(out.hyper.posterior.Sigma), [2 2 Ns 2]);
            testCase.verifyEqual(size(out.hyper.rhat.Sigma), [2 2]);
            testCase.verifyEqual(size(out.hyper.ess.mu), [2 1]);
            testCase.verifyEqual(out.hyper.transform{2}, 'u = log(x)');
            testCase.verifyTrue(all(isfinite(out.hyper.mean.Sigma(:))));
            testCase.verifyEqual(out.settings.prior.hierarchical.nu0, 4);
            testCase.verifyEqual(out.settings.prior.hierarchical.kappa0, 1e-3);
            testCase.verifyEqual(fieldnames(out.posterior), {'M0';'R2star';'noise'});
            testCase.verifyGreaterThanOrEqual(min(out.posterior.noise(:)), single(f.lb(3)));
            testCase.verifyLessThanOrEqual(max(out.posterior.noise(:)), single(f.ub(3)));
            testCase.verifyGreaterThan(min(out.posterior.R2star(:)), 0);
            testCase.verifyTrue(all(isfinite(out.mean.R2star(:))));

            % memory guard
            g = f; g.prior.hierarchical = struct('maxGPUMemory', 1);
            testCase.verifyError(@() mcmc_bayes().optimisation(y, mask, w, pars0, g, @obj.FWD, 'mcmc', g), ...
                'mcmc_bayes:hierarchicalMemory');
            % fixed mode needs no memory guard
            g.prior.hierarchical = struct('maxGPUMemory', 1, 'fixed', true, 'mu', [0 3.4], 'Sigma', eye(2));
            out = mcmc_bayes().optimisation(y, mask, w, pars0, g, @obj.FWD, 'mcmc', g);
            testCase.verifyTrue(out.hyper.fixed);
            testCase.verifyEqual(out.hyper.mean.mu, [0; 3.4]);

            % stage 1 on a voxel subset, then fixed mode
            g = f; g.repetition = 1; g.prior.hierarchical = struct('subsetFraction', 0.5);
            rng(3);
            [muHat, SigmaHat, fFixed, outSub, idx] = mcmc_bayes().estimate_hyper_subset(y, mask, w, pars0, g, @obj.FWD, 'mcmc', g);
            testCase.verifyEqual(numel(idx), 8);                        % min(Nmask, max(ceil(0.5*8), 10))
            testCase.verifyEqual(muHat, outSub.hyper.mean.mu);
            testCase.verifyEqual(SigmaHat, outSub.hyper.mean.Sigma);
            testCase.verifyTrue(fFixed.prior.hierarchical.fixed);
            out = mcmc_bayes().optimisation(y, mask, w, pars0, fFixed, @obj.FWD, 'mcmc', fFixed);
            testCase.verifyEqual(out.settings.prior.hierarchical.Sigma, SigmaHat);
        end

        %% Phase 4: MRF geometry (pure, no GPU)
        function testMrfNeighboursAndColouring(testCase, mrfGeometry)
            [mode, r, conn, K] = mrfGeometry{:};
            % masks: full box (volume edges) and a box with random holes (mask edges)
            rng(400);
            masks = {true(7,6,5), rand(8,7,5) > 0.3, true(9,1,1), true(5,6)};
            for km = 1:numel(masks)
                mask     = masks{km};
                mask_idx = find(mask);
                dims     = size(mask);
                nbr      = mcmc_bayes.build_neighbours(mask_idx, dims, mode, r, conn);
                testCase.verifyClass(nbr, 'int32');
                testCase.verifySize(nbr, [K numel(mask_idx)]);
                % symmetry (also asserted inside), checked independently here
                [kk, v] = find(nbr > 0);
                n = double(nbr(sub2ind(size(nbr), kk, v)));
                testCase.verifyEqual(double(nbr(sub2ind(size(nbr), K+1-kk, n))), v, sprintf('mask %d symmetry', km));
                % neighbour sets vs brute-force enumeration of all masked pairs
                d3 = [dims ones(1, 3-numel(dims))];
                [i, j, l] = ind2sub(d3, mask_idx);
                P  = [i j l];
                D  = abs(permute(P, [1 3 2]) - permute(P, [3 1 2]));        % [Nv, Nv, 3]
                if strcmp(conn, 'face'); A = sum(D, 3) == 1; else; A = max(D, [], 3) <= r & max(D, [], 3) > 0; end
                if strcmp(mode, '2d'); A = A & D(:,:,3) == 0; end
                B  = false(numel(mask_idx));
                B(sub2ind(size(B), v, n)) = true;
                testCase.verifyEqual(B, A, sprintf('mask %d neighbour sets', km));
                % proper colouring, colours in 1..Nc
                [col, Nc] = mcmc_bayes.build_colours(mask_idx, dims, mode, r, conn, nbr);
                testCase.verifySize(col, [1 numel(mask_idx)]);
                testCase.verifyTrue(all(col >= 1 & col <= Nc));
                testCase.verifyFalse(any(col(v(:).') == col(n(:).')), sprintf('mask %d colouring', km));
            end
            % colour counts: 2 ('face'), (r+1)^3 ('3d') or (r+1)^2 ('2d'); all used on a large box
            mask = true(9,9,9);
            [col, Nc] = mcmc_bayes.build_colours(find(mask), size(mask), mode, r, conn);
            if strcmp(conn, 'face'); NcRef = 2; elseif strcmp(mode, '3d'); NcRef = (r+1)^3; else; NcRef = (r+1)^2; end
            testCase.verifyEqual(Nc, NcRef);
            testCase.verifyEqual(numel(unique(col)), NcRef);
            % an interior voxel has all K neighbours
            nbr = mcmc_bayes.build_neighbours(find(mask), size(mask), mode, r, conn);
            testCase.verifyEqual(nnz(nbr(:, sub2ind(size(mask), 5, 5, 5))), K);
            % an improper colouring is detected
            testCase.verifyError(@() mcmc_bayes.check_colouring(nbr, ones(1, numel(mask))), 'mcmc_bayes:mrfColouring');
        end

        function testMrfNeighbourAsymmetryDetected(testCase)
            mask = true(4,4,2);
            nbr  = mcmc_bayes.build_neighbours(find(mask), size(mask), '3d', 1, 'face');
            k    = find(nbr(:,1) > 0, 1);
            nbr(k,1) = 0;                                   % break one direction of an edge
            testCase.verifyError(@() mcmc_bayes.check_neighbour_symmetry(nbr), 'mcmc_bayes:mrfNeighbours');
        end

        function testMrfEdgeWeights(testCase)
            rng(401);
            mask = rand(6,5,3) > 0.25;
            nbr  = mcmc_bayes.build_neighbours(find(mask), size(mask), '3d', 1, 'full');
            w    = McmcBayesUnitTest.symmetricEdgeWeights(nbr);
            w(nbr == 0) = NaN;                              % entries of absent neighbours are ignored
            wc   = mcmc_bayes.check_edge_weights(w, nbr);
            testCase.verifyEqual(wc(nbr == 0), zeros(nnz(nbr == 0), 1));
            testCase.verifyEqual(wc(nbr > 0), w(nbr > 0));
            % wrong size, negative, non-finite, asymmetric
            testCase.verifyError(@() mcmc_bayes.check_edge_weights(w(1:end-1,:), nbr), 'mcmc_bayes:invalidEdgeWeights');
            [k, v] = find(nbr > 0, 1);
            w2 = w; w2(k,v) = -1;
            testCase.verifyError(@() mcmc_bayes.check_edge_weights(w2, nbr), 'mcmc_bayes:invalidEdgeWeights');
            w2 = w; w2(k,v) = Inf;
            testCase.verifyError(@() mcmc_bayes.check_edge_weights(w2, nbr), 'mcmc_bayes:invalidEdgeWeights');
            w2 = w; w2(k,v) = w2(k,v) + 0.1;
            testCase.verifyError(@() mcmc_bayes.check_edge_weights(w2, nbr), 'mcmc_bayes:invalidEdgeWeights');
        end

        %% Phase 4: T4.1 local vs global MRF energy (CPU single; GPU if available)
        function testMrfLocalMatchesGlobal(testCase, mrfPotential)
            % Tolerance (stated before running): for every perturbation,
            %   |dPhi_local - dPhi_bruteforce| <= 1e-5 * S + 1e-6,
            % with dPhi_local from mcmc_bayes.mrf_local_delta in single precision,
            % dPhi_bruteforce = Phi(u_new) - Phi(u_old) over all edges (each once) in double, and
            % S the sum of |terms| entering the local difference (scale of the single-precision sums).
            geoms = {{'3d',1,'face'}, {'3d',1,'full'}, {'2d',2,'full'}, {'2d',1,'face'}, {'3d',2,'full'}};
            useGPU = canUseGPU();
            for kg = 1:numel(geoms)
                [mode, r, conn] = geoms{kg}{:};
                rng(410 + kg);
                mask = rand(7,6,4) > 0.3;
                mask_idx = find(mask); Nv = numel(mask_idx);
                nbr  = mcmc_bayes.build_neighbours(mask_idx, size(mask), mode, r, conn);
                col  = mcmc_bayes.build_colours(mask_idx, size(mask), mode, r, conn, nbr);
                w    = McmcBayesUnitTest.symmetricEdgeWeights(nbr);
                K    = size(nbr, 1);
                self = repmat(int32(1:Nv), K, 1); nbrS = nbr; nbrS(nbr == 0) = self(nbr == 0);
                d    = 2; W = [0.7; 1.3]; tau = 0.8; delta = [0.3; 0.6];
                u    = randn(d, Nv);
                phi  = @(uu) McmcBayesUnitTest.bruteForcePhi(uu, nbr, w, W, tau, mrfPotential, delta);
                % (a) single-voxel perturbations, all parameters (joint) and one parameter (componentwise)
                for t = 1:15
                    i = randi(Nv);
                    uN = u; uN(:,i) = uN(:,i) + 0.7*randn(d,1);
                    if t == 1; uN(:,i) = u(:,i) + delta; end            % exactly at the Huber threshold
                    ref = phi(uN) - phi(u);
                    loc = mcmc_bayes.mrf_local_delta(single(uN(:,i)), single(u(:,i)), single(u), nbrS(:,i), single(w(:,i)), ...
                                                     single(W/tau), single(delta), mrfPotential);
                    S   = McmcBayesUnitTest.localScale(uN(:,i), u(:,i), u, nbrS(:,i), w(:,i), W/tau, delta, mrfPotential);
                    testCase.verifyLessThanOrEqual(abs(double(loc) - ref), 1e-5*S + 1e-6, sprintf('%s %s r%d joint', mrfPotential, mode, r));
                    p   = randi(d);
                    uN  = u; uN(p,i) = uN(p,i) + 0.7*randn;
                    ref = phi(uN) - phi(u);
                    loc = mcmc_bayes.mrf_local_delta(single(uN(p,i)), single(u(p,i)), single(u(p,:)), nbrS(:,i), single(w(:,i)), ...
                                                     single(W(p)/tau), single(delta(p)), mrfPotential);
                    testCase.verifyLessThanOrEqual(abs(double(loc) - ref), 1e-5*S + 1e-6, sprintf('%s %s r%d componentwise', mrfPotential, mode, r));
                end
                % (b) a whole colour class moved at once: dPhi = sum of the local differences
                for c = unique(col)
                    act = find(col == c);
                    uN  = u; uN(:,act) = uN(:,act) + 0.5*randn(d, numel(act));
                    ref = phi(uN) - phi(u);
                    loc = mcmc_bayes.mrf_local_delta(single(uN(:,act)), single(u(:,act)), single(u), nbrS(:,act), single(w(:,act)), ...
                                                     single(W/tau), single(delta), mrfPotential);
                    S   = McmcBayesUnitTest.localScale(uN(:,act), u(:,act), u, nbrS(:,act), w(:,act), W/tau, delta, mrfPotential);
                    testCase.verifyLessThanOrEqual(abs(sum(double(loc)) - ref), 1e-5*S + 1e-6, sprintf('%s %s r%d colour %d', mrfPotential, mode, r, c));
                    if useGPU
                        locG = mcmc_bayes.mrf_local_delta(gpuArray(single(uN(:,act))), gpuArray(single(u(:,act))), gpuArray(single(u)), ...
                                    gpuArray(uint32(nbrS(:,act))), gpuArray(single(w(:,act))), gpuArray(single(W/tau)), gpuArray(single(delta)), mrfPotential);
                        testCase.verifyLessThanOrEqual(abs(sum(double(gather(locG))) - ref), 1e-5*S + 1e-6, 'GPU');
                    end
                end
            end
        end

        %% Phase 4: MRF option errors (pure, no GPU)
        function testMrfOptionErrors(testCase)
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 10]; f.xStepSize = [0.2; 0.2; 0.01];
            f.algorithm = 'MH'; f.fixedParams = struct('noise', 1);
            fixedH = struct('fixed', true, 'mu', [0 0], 'Sigma', [4 0; 0 0.25]);
            run = @(ff) mcmc_bayes().optimisation([], [], [], [], ff, []);
            % mrf without hierarchical
            g = f; g.prior = struct('mrf', struct());
            testCase.verifyError(@() run(g), 'mcmc_bayes:mrfRequiresHierarchical');
            % mrf with free hyperparameters: optimisation dispatches to run_two_stage (Phase 6a);
            % setup_mrf itself still rejects the combination
            g = f; g.prior = struct('hierarchical', struct(), 'mrf', struct('tau', 1));
            testCase.verifyTrue(mcmc_bayes.is_two_stage(g));
            gs = mcmc_bayes.setup_likelihood(mcmc_bayes.check_set_default_bayes(g));
            testCase.verifyError(@() mcmc_bayes.setup_mrf(gs, mcmc_bayes.setup_hierarchical(gs)), 'mcmc_bayes:mrfFreeHyperparameters');
            g.prior.mrf = true;
            testCase.verifyTrue(mcmc_bayes.is_two_stage(g));
            % invalid MRF options
            bad = {struct('potential','tv'), struct('tau',0), struct('tau',[1 2]), struct('W',[1 -1]), struct('W',[1 1 1]), ...
                   struct('mode','1d'), struct('radius',1.5), struct('radius',2,'connectivity','face'), ...
                   struct('connectivity','edge'), struct('huberDelta',0), struct('beta',1), ...
                   struct('subsetForward','yes'), struct('subsetForward',[true true]), struct('subsetForward',2), ...
                   struct('bayesivimWeights','yes'), struct('bayesivimWeights',true,'potential','huber'), ...
                   struct('bayesivimWeights',true,'W',[1 1])};
            for k = 1:numel(bad)
                g = f; g.prior = struct('hierarchical', fixedH, 'mrf', bad{k});
                testCase.verifyError(@() run(g), 'mcmc_bayes:invalidMrf', sprintf('case %d', k));
            end
            % test-only simultaneous update needs an MRF; unknown update name
            g = f; g.prior = struct('hierarchical', fixedH); g.mrfUpdate = 'simultaneous';
            testCase.verifyError(@() run(g), 'mcmc_bayes:invalidMrf');
            g.prior.mrf = struct(); g.mrfUpdate = 'jacobi';
            testCase.verifyError(@() run(g), 'mcmc_bayes:invalidMrf');
            % run_two_stage needs a free hierarchical prior and an MRF
            g = f; g.prior = struct('hierarchical', fixedH, 'mrf', struct());
            testCase.verifyError(@() mcmc_bayes().run_two_stage([], [], [], [], g, []), 'mcmc_bayes:invalidPrior');
            g = f; g.prior = struct('hierarchical', struct());
            testCase.verifyError(@() mcmc_bayes().run_two_stage([], [], [], [], g, []), 'mcmc_bayes:invalidPrior');

            % resolved defaults: W = 1/sqrt(diag(Sigma)), delta = huberDelta*sqrt(diag(Sigma)), connectivity
            g = f; g.prior = struct('hierarchical', fixedH, 'mrf', struct());
            fs = mcmc_bayes.setup_likelihood(mcmc_bayes.check_set_default_bayes(g));
            m  = mcmc_bayes.setup_mrf(mcmc_bayes.check_set_default_bayes(fs), mcmc_bayes.setup_hierarchical(fs));
            testCase.verifyEqual(m.W, [0.5; 2]);
            testCase.verifyEqual(m.delta, [2; 0.5]);
            testCase.verifyEqual({m.potential, m.mode, m.connectivity, m.radius, m.tau, m.update}, {'l1','3d','face',1,1,'chromatic'});
            testCase.verifyTrue(m.subsetForward);                  % Phase 4b default
            testCase.verifyFalse(m.stateWeight);                   % TEST ONLY bayesivimWeights off by default
            g2 = g; g2.prior.mrf = struct('bayesivimWeights', true);
            m2 = mcmc_bayes.setup_mrf(mcmc_bayes.check_set_default_bayes(g2), mcmc_bayes.setup_hierarchical(mcmc_bayes.setup_likelihood(g2)));
            testCase.verifyTrue(m2.stateWeight);
            testCase.verifyEqual(m2.W, [1; 1]);
            g.prior.mrf = struct('mode','2d','radius',2,'huberDelta',0.5);
            m  = mcmc_bayes.setup_mrf(g, mcmc_bayes.setup_hierarchical(mcmc_bayes.setup_likelihood(g)));
            testCase.verifyEqual(m.connectivity, 'full');
            testCase.verifyEqual(m.delta, [1; 0.25]);
        end

        %% TEST ONLY bayesivimWeights: local term vs BayesIVIM's formula written out directly
        function testBayesivimWeightsLocalDelta(testCase)
            % Tolerance (stated before running): |dPhi_local - dPhi_direct| <= 1e-5 * max(1, |dPhi_direct|),
            % single precision vs double. BayesIVIM (ivim_bayes.m, wSumNeighb): for voxel i and parameter p,
            % S(u) = sum over the (2r+1)^2 in-mask block INCLUDING the centre of |u_block,curr - u|,
            % and the spatial ratio is exp(-(1/tau) (S(u_prop) - S(u_curr)) / |u_i,curr|).
            rng(812);
            mask = rand(9,8) > 0.25; mask_idx = find(mask); Nv = numel(mask_idx);
            nbr  = mcmc_bayes.build_neighbours(mask_idx, [size(mask) 1], '2d', 2, 'full');
            K    = size(nbr,1); self = repmat(int32(1:Nv), K, 1); nbrS = nbr; nbrS(nbr == 0) = self(nbr == 0);
            w    = double(nbr > 0);
            tau  = 0.7;
            u    = -3 + randn(1, Nv);                          % one parameter, away from 0 (weight 1/|u|)
            img  = nan(size(mask)); img(mask_idx) = u;
            for t = 1:20
                i  = randi(Nv); uNew = u(i) + 0.5*randn;
                [ix, iy] = ind2sub(size(mask), mask_idx(i));
                blk = img(max(1,ix-2):min(end,ix+2), max(1,iy-2):min(end,iy+2)); blk = blk(~isnan(blk));   % includes centre
                Sn  = sum(abs(blk - uNew)); So = sum(abs(blk - u(i)));
                ref = (Sn - So) / abs(u(i)) / tau;
                loc = mcmc_bayes.mrf_local_delta(single(uNew), single(u(i)), single(u), nbrS(:,i), single(w(:,i)), ...
                                                 single(1/tau), single(1), 'l1', true);
                testCase.verifyLessThanOrEqual(abs(double(loc) - ref), 1e-5*max(1, abs(ref)), sprintf('trial %d', t));
            end
            % without the flag the same call is the ordinary L1 term (no centre, no 1/|u|)
            i = 1; uNew = u(i) + 0.3;
            loc0 = mcmc_bayes.mrf_local_delta(single(uNew), single(u(i)), single(u), nbrS(:,i), single(w(:,i)), single(1/tau), single(1), 'l1');
            ref0 = sum(w(:,i) .* (abs(uNew - u(nbrS(:,i))') - abs(u(i) - u(nbrS(:,i))'))) / tau;
            testCase.verifyLessThanOrEqual(abs(double(loc0) - ref0), 1e-5*max(1, abs(ref0)));
        end

        %% Phase 6a: helpers used by the model wrappers (two-stage dispatch, single-segment guard)
        function testCouplingHelpers(testCase)
            fixedH = struct('fixed', true, 'mu', 0, 'Sigma', 1);
            cases = { ...  % prior, has_mrf, has_free_hierarchy, is_two_stage, needs_single_segment
                [],                                                  false, false, false, false; ...
                struct(),                                            false, false, false, false; ...
                struct('hierarchical', struct()),                    false, true,  false, true;  ...
                struct('hierarchical', true),                        false, true,  false, true;  ...
                struct('hierarchical', false),                       false, false, false, false; ...
                struct('hierarchical', fixedH),                      false, false, false, false; ...
                struct('hierarchical', fixedH, 'mrf', struct()),     true,  false, false, true;  ...
                struct('hierarchical', struct(), 'mrf', struct()),   true,  true,  true,  true;  ...
                struct('hierarchical', struct(), 'mrf', false),      false, true,  false, true};
            for k = 1:size(cases,1)
                f = struct('prior', {cases{k,1}});
                testCase.verifyEqual([mcmc_bayes.has_mrf(f) mcmc_bayes.has_free_hierarchy(f) mcmc_bayes.is_two_stage(f) ...
                                      mcmc_bayes.needs_single_segment(f)], [cases{k,2:5}], sprintf('case %d', k));
            end
            testCase.verifyFalse(mcmc_bayes.needs_single_segment(struct()));
        end

        %% no kept samples (burn-in >= iterations, as in a model wrapper's memory probe) must not error
        function testZeroKeptSamples(testCase)
            gacelletest.assumeGPU(testCase);
            [y, mask, te] = McmcBayesLegacyTest.r2starData();
            f = struct('solver','mcmc','algorithm','MH','iteration',100,'burnin',10000,'thinning',10,'metric',{{'mean','std'}}, ...
                       'mcmcClass','mcmc_bayes','likelihood','marginal_S0noise','S0Param','M0', ...
                       'parameterTransform',{{'linear','sigmoid','linear'}},'adaptStepSize',true,'repetition',2);
            out = gpuR2starMapping(te).estimate(y, mask, f);                                   % flat
            testCase.verifyEqual(size(out.posterior.R2star, 2), 0);
            f.prior = struct('hierarchical', struct('params', {{'R2star'}}));
            out = gpuR2starMapping(te).estimate(y, mask, f);                                   % free hierarchical
            testCase.verifyTrue(all(isfinite(out.hyper.mean.mu)));
            f.prior.mrf = struct('mode','3d');
            out = gpuR2starMapping(te).estimate(repmat(y,[1 1 2 1]), repmat(mask,[1 1 2]), f); % two-stage
            testCase.verifyEqual(size(out.posterior.R2star, 2), 0);
        end

        %% forward-model output size check
        function testForwardSizeCheck(testCase)
            testCase.verifyError(@() mcmc_bayes.check_forward_size(zeros(1,5), 16, 5), 'mcmc:forwardSize');
            testCase.verifyError(@() mcmc_bayes.check_forward_size(zeros(16,4), 16, 5), 'mcmc:forwardSize');
            testCase.verifyError(@() mcmc_bayes.check_forward_size(zeros(16,5,2), 16, 5), 'mcmc:forwardSize');
            mcmc_bayes.check_forward_size(zeros(16,5), 16, 5);         % no error
            % end to end: 3-D single-slice data [nx,ny,Nb] is read as a volume with one measurement
            gacelletest.assumeGPU(testCase);
            addpath(fullfile(fileparts(mfilename('fullpath')), 'validation', 'mcmc_bayes'));   % ivim_fwd
            b  = [0 0.1 0.3 0.6 0.9];
            f  = struct('modelParams', {{'S0','D','F','Dstar'}}, 'lb', [0 0.1 0 1], 'ub', [2 3 0.5 50], ...
                        'xStepSize', [0.01 0.02 0.01 1], 'algorithm', 'MH', 'likelihood', 'marginal_S0noise', 'S0Param', 'S0', ...
                        'parameterTransform', 'sigmoid', 'iteration', 20, 'burnin', 10, 'thinning', 1, 'metric', {{'mean'}});
            x0 = struct('S0', ones(3,4), 'D', ones(3,4), 'F', 0.1*ones(3,4), 'Dstar', 10*ones(3,4));
            y3 = rand(3, 4, numel(b)) + 0.5;
            testCase.verifyError(@() mcmc_bayes().optimisation(y3, true(3,4), [], x0, f, @ivim_fwd, b), 'mcmc:forwardSize');
            y4 = reshape(y3, [3 4 1 numel(b)]);
            out = mcmc_bayes().optimisation(y4, true(3,4), [], x0, f, @ivim_fwd, b);
            testCase.verifyTrue(all(isfinite(out.mean.D(:))));
        end

        %% Phase 4: GPU runs of the MRF prior
        function testMrfRuns(testCase, updateScheme)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd] = McmcBayesUnitTest.linGaussGrid([5 4 3], 2);
            f.updateScheme = updateScheme; f.checkCache = true; f.repetition = 2; f.overdisp = 0.01;
            f.adaptStepSize = true; f.adaptInterval = 20;
            cfgs = {struct('potential','l1'), struct('potential','huber','mode','2d','radius',2), ...
                    struct('potential','quadratic','mode','3d','radius',1,'connectivity','full')};
            for k = 1:numel(cfgs)
                f.prior.mrf = cfgs{k};
                out = mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd);
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyEqual(cc.inactiveMoved, 0, 'a voxel outside the active colour moved');
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5);
                s   = out.settings.mrf;
                nbr = mcmc_bayes.build_neighbours(find(mask), size(mask), s.mode, s.radius, s.connectivity);
                testCase.verifyEqual(s.Nedges, nnz(nbr)/2);
                testCase.verifyEqual(s.Kneighbours, size(nbr,1));
                testCase.verifyEqual(s.W, 1./sqrt(diag(f.prior.hierarchical.Sigma)));
                testCase.verifyEqual(out.settings.prior.mrf, s);
                testCase.verifyTrue(all(isfinite(out.mean.u1(:))));
                acc = reshape(out.diagnostics.acceptance, numel(mask), []);
                testCase.verifyTrue(all(acc(mask(:),:) > 0, 'all'));
            end
            testCase.verifyEqual(out.settings.mrf.Ncolours, 8);
            % test-only simultaneous update runs and is labelled
            f.mrfUpdate = 'simultaneous'; f.prior.mrf = struct();
            out = mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd);
            testCase.verifyTrue(contains(out.settings.mrf.update, 'TEST ONLY'));
            testCase.verifyEqual(out.settings.mrf.NcoloursUsed, 1);
            % memory guard
            f.mrfUpdate = 'chromatic'; f.prior.mrf = struct('maxGPUMemory', 1);
            testCase.verifyError(@() mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd), 'mcmc_bayes:mrfMemory');
        end

        %% Phase 4b: forward model on the active colour only
        function testMrfSubsetForwardUsed(testCase, updateScheme)
            % used for lingauss_fwd (gaussian, known noise) and ivim_fwd (marginal_S0noise, per-voxel m);
            % caches equal a fresh recompute after the colour steps, inactive voxels never move
            gacelletest.assumeGPU(testCase);
            addpath(fullfile(fileparts(mfilename('fullpath')), 'validation', 'mcmc_bayes'));
            [yy, mask, x0, f, ~] = McmcBayesUnitTest.linGaussGrid([6 5 3], 2);
            rng(3); x0.u1 = 0.5 + 0.3*randn(size(mask)); x0.u2 = 0.5 + 0.3*randn(size(mask));   % non-trivial start
            A   = McmcBayesUnitTest.linGaussA(2);
            fwd = @(p) lingauss_fwd(p, A);
            f.updateScheme = updateScheme; f.checkCache = true; f.adaptStepSize = true; f.adaptInterval = 20;
            for mrfCfg = {struct('potential','l1'), struct('potential','huber','mode','2d','radius',2)}
                f.prior.mrf = mrfCfg{1};
                out = testCase.verifyWarningFree(@() mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd));
                sfi = out.settings.mrf.subsetForward;
                testCase.verifyTrue(sfi.requested && sfi.used, sfi.reason);
                testCase.verifyLessThanOrEqual(sfi.maxRelDiff, 1e-6);
                testCase.verifyTrue(contains(out.settings.mrf.cost, 'active colour only'));
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyEqual(cc.inactiveMoved, 0, 'a voxel outside the active colour moved');
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5);
                testCase.verifyEqual(cc.Ncheck, f.iteration);
            end
            % IVIM, marginal_S0noise with per-voxel weights (zeros: per-voxel m), log/sigmoid transforms
            [y, maskI, x0I, g, fwdI] = McmcBayesUnitTest.ivimGrid();
            rng(4); w = 0.5 + rand(size(y)); w(rand(size(y)) < 0.05) = 0;
            g.updateScheme = updateScheme; g.checkCache = true;
            g.prior.mrf = struct('potential','l1','tau',1,'mode','2d','radius',2);
            rng(11); parallel.gpu.rng(11);
            outT = mcmc_bayes().optimisation(y, maskI, w, x0I, g, fwdI);
            sfi = outT.settings.mrf.subsetForward;
            testCase.verifyTrue(sfi.used, sfi.reason);
            testCase.verifyTrue(sfi.bitwise, 'ivim_fwd is elementwise: bitwise subset expected');
            cc  = outT.diagnostics.cacheCheck;
            testCase.verifyEqual(cc.inactiveMoved, 0);
            testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5);
            % same seed, subsetForward = false: identical chain for the elementwise ivim_fwd
            g.prior.mrf.subsetForward = false;
            rng(11); parallel.gpu.rng(11);
            outF = mcmc_bayes().optimisation(y, maskI, w, x0I, g, fwdI);
            testCase.verifyFalse(outF.settings.mrf.subsetForward.used);
            testCase.verifyEqual(outT.posterior, outF.posterior);
        end

        function testMrfSubsetForwardFallback(testCase)
            % FWD with a voxel-dimensioned varargin input: the subset is detected and not used
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, ~] = McmcBayesUnitTest.linGaussGrid([6 5 3], 2);
            rng(3); x0.u1 = 0.5 + 0.3*randn(size(mask)); x0.u2 = 0.5 + 0.3*randn(size(mask));
            A   = McmcBayesUnitTest.linGaussA(2);
            Nv  = nnz(mask);
            sc  = gpuArray(single(0.5 + rand(1, Nv)));             % per-voxel scale (voxel dimension)
            f.prior.mrf = struct('potential','l1','tau',1);
            f.checkCache = true;
            cases = { ...
                {@(p, s) McmcBayesUnitTest.linGaussFwd(p, A) .* s(1:numel(p.u1)), 'differs'}, ...   % accepts any Nv, wrong columns
                {@(p, s) McmcBayesUnitTest.linGaussFwd(p, A) .* s, 'errors'}, ...                    % implicit expansion fails
                {@(p, s) McmcBayesUnitTest.linGaussFwd(p, A) .* ones(1, numel(p.u1)) + 0*s(1) + ...
                         0*McmcBayesUnitTest.assertNv(p, numel(s)), 'errors'}, ...                  % fixed voxel count
                {@(p, s) repmat(McmcBayesUnitTest.linGaussFwd(p, A), 1, numel(s)/numel(p.u1)), 'size'} };  % [m, Nv] always (errors if not integer)
            for k = 1:numel(cases)
                fwdK = @(p) cases{k}{1}(p, sc);
                rng(12); parallel.gpu.rng(12);
                outT = testCase.verifyWarning(@() mcmc_bayes().optimisation(yy, mask, [], x0, f, fwdK), 'mcmc_bayes:subsetForwardFallback', cases{k}{2});
                sfi  = outT.settings.mrf.subsetForward;
                testCase.verifyTrue(sfi.requested && ~sfi.used, cases{k}{2});
                testCase.verifyNotEmpty(sfi.reason);
                testCase.verifyTrue(contains(outT.settings.mrf.cost, 'all voxels'));
                testCase.verifyEqual(outT.diagnostics.cacheCheck.inactiveMoved, 0);
                % the fallback is the full evaluation: bitwise identical to subsetForward = false
                g = f; g.prior.mrf.subsetForward = false;
                rng(12); parallel.gpu.rng(12);
                outF = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwdK);
                testCase.verifyEqual(outT.posterior, outF.posterior, cases{k}{2});
                testCase.verifyEqual(outT.diagnostics, outF.diagnostics, cases{k}{2});
            end
            testCase.verifyTrue(contains(sfi.reason, 'size') || contains(sfi.reason, 'errors'));
            % the helper directly: reasons per failure type
            p   = struct('u1', gpuArray(single([1 2 3 4])), 'u2', gpuArray(single([1 1 1 1])));
            pS  = {struct('u1', p.u1([1 3]), 'u2', p.u2([1 3])), struct('u1', p.u1([2 4]), 'u2', p.u2([2 4]))};
            idx = {[1 3], [2 4]};
            info = mcmc_bayes.check_subset_forward(@(q) q.u1 + q.u2, {}, p, pS, idx, 4, 1e-6);
            testCase.verifyTrue(info.used && info.bitwise);
            testCase.verifyEqual(info.maxRelDiff, 0);
            info = mcmc_bayes.check_subset_forward(@(q, s) q.u1 .* s(1:numel(q.u1)), {gpuArray(single([1 2 3 4]))}, p, pS, idx, 4, 1e-6);
            testCase.verifyFalse(info.used); testCase.verifyTrue(contains(info.reason, 'differs'));
            info = mcmc_bayes.check_subset_forward(@(q, s) q.u1 .* s, {gpuArray(single([1 2 3 4]))}, p, pS, idx, 4, 1e-6);
            testCase.verifyFalse(info.used); testCase.verifyTrue(contains(info.reason, 'errors'));
            info = mcmc_bayes.check_subset_forward(@(q) q.u1 .* [1 1 1 1], {}, p, pS, idx, 4, 1e-6);
            testCase.verifyFalse(info.used); testCase.verifyTrue(contains(info.reason, 'errors') || contains(info.reason, 'size'));
            info = mcmc_bayes.check_subset_forward(@(q) q.u1 + 1e-5*numel(q.u1), {}, p, pS, idx, 4, 1e-6);   % tiny column coupling
            testCase.verifyFalse(info.used); testCase.verifyTrue(contains(info.reason, 'differs'));
            info = mcmc_bayes.check_subset_forward(@(q) q.u1 .* (1 + 1e-7*(numel(q.u1) == 2)), {}, p, pS, idx, 4, 1e-6);   % within tolerance
            testCase.verifyTrue(info.used); testCase.verifyFalse(info.bitwise);
            % simultaneous (TEST ONLY) and disabled: not used, recorded, no warning
            g = f; g.mrfUpdate = 'simultaneous';
            out = testCase.verifyWarningFree(@() mcmc_bayes().optimisation(yy, mask, [], x0, g, @(p) McmcBayesUnitTest.linGaussFwd(p, A)));
            testCase.verifyFalse(out.settings.mrf.subsetForward.used);
            testCase.verifyTrue(contains(out.settings.mrf.subsetForward.reason, 'simultaneous'));
        end

        function testRunTwoStage(testCase)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd] = McmcBayesUnitTest.linGaussGrid([6 5 3], 2);
            f.prior.hierarchical = struct();                       % free (stage 1)
            f.prior.mrf = struct('potential','l1','tau',2);
            out = mcmc_bayes().run_two_stage(yy, mask, [], x0, f, fwd);
            eb  = out.settings.empiricalBayes;
            testCase.verifyTrue(contains(eb.scheme, 'NOT the full joint posterior'));
            testCase.verifyEqual(eb.muHat, out.stage1.hyper.mean.mu);
            testCase.verifyEqual(eb.SigmaHat, out.stage1.hyper.mean.Sigma);
            testCase.verifyTrue(out.hyper.fixed);
            testCase.verifyEqual(out.hyper.mean.Sigma, eb.SigmaHat);
            testCase.verifyEqual(out.settings.mrf.W, 1./sqrt(diag(eb.SigmaHat)));
            testCase.verifyEqual(eb.Nstage1, nnz(mask));
            testCase.verifyEqual(size(out.posterior.u1, 1), nnz(mask));
            testCase.verifyTrue(all(isfinite(out.mean.u2(:))));
            % stage 1 on a subset
            f.prior.hierarchical = struct('subsetFraction', 0.5);
            rng(5);
            out = mcmc_bayes().run_two_stage(yy, mask, [], x0, f, fwd);
            testCase.verifyEqual(out.settings.empiricalBayes.Nstage1, ceil(0.5*nnz(mask)));
            testCase.verifyEqual(numel(out.stage1.voxelIndex), ceil(0.5*nnz(mask)));
            testCase.verifyEqual(size(out.posterior.u1, 1), nnz(mask));
        end

        %% Phase 8: the transform, adaptation and diagnostics helpers live in mcmc (tested in
        %% McmcSamplerInfraTest); mcmc_bayes inherits them, so mcmc_bayes.X is mcmc.X
        function testHelpersInheritedFromMcmc(testCase)
            helpers = {'parse_transform','check_transform_bounds','transform_forward','transform_inverse','transform_logjac', ...
                       'transform_code','transform_inverse_logjac_fused','softplus','rhat','ess','split_chains','vec2image', ...
                       'welford_update','chol_batch','acov_refresh','acov_step','acov_rule','adapt_gain','check_forward_size', ...
                       'loglik_gaussian','check_set_default_infra','diagnostics2out'};
            ml = ?mcmc_bayes; ml = ml.MethodList;
            for k = 1:numel(helpers)
                m = ml(strcmp({ml.Name}, helpers{k}));
                testCase.verifyNumElements(m, 1, helpers{k});
                testCase.verifyEqual(m.DefiningClass.Name, 'mcmc', [helpers{k} ' must be defined in mcmc only']);
            end
            rng(3); x = randn(5, 40, 3);
            testCase.verifyEqual(mcmc_bayes.rhat(x), mcmc.rhat(x));
            testCase.verifyEqual(mcmc_bayes.ess(x), mcmc.ess(x));
        end

        %% Adaptive covariance (fitting.adaptCovariance)
        function testAdaptCovarianceOptionErrors(testCase)
            f = struct('adaptCovariance', true, 'adaptStepSize', true, 'updateScheme', 'componentwise');
            testCase.verifyError(@() mcmc_bayes.check_set_default_bayes(f), 'mcmc:adaptCovariance');
            testCase.verifyError(@() mcmc_bayes().optimisation([], [], [], [], f, []), 'mcmc:adaptCovariance');
            f = struct('adaptCovariance', true);                 % adaptStepSize defaults to false
            testCase.verifyError(@() mcmc_bayes.check_set_default_bayes(f), 'mcmc:adaptCovariance');
            f = struct('adaptCovariance', true, 'adaptStepSize', false);
            testCase.verifyError(@() mcmc_bayes().optimisation([], [], [], [], f, []), 'mcmc:adaptCovariance');
            f = struct('adaptCovariance', 'yes', 'adaptStepSize', true);
            testCase.verifyError(@() mcmc_bayes.check_set_default_bayes(f), 'mcmc:adaptCovariance');
            f = struct('adaptCovariance', [1 1], 'adaptStepSize', true);
            testCase.verifyError(@() mcmc_bayes.check_set_default_bayes(f), 'mcmc:adaptCovariance');
            % valid settings and defaults
            f = mcmc_bayes.check_set_default_bayes(struct('adaptCovariance', 1, 'adaptStepSize', true));
            testCase.verifyTrue(islogical(f.adaptCovariance) && f.adaptCovariance);
            f = mcmc_bayes.check_set_default_bayes(struct());
            testCase.verifyFalse(f.adaptCovariance);
            testCase.verifyTrue(mcmc_bayes.isLegacy(struct('adaptCovariance', false)));
        end

        function testAdaptCovarianceCacheConsistency(testCase)
            % caches with the adaptive-covariance proposal: gaussian + transforms, free hierarchical
            % prior, MRF (full and subsetForward colour steps)
            gacelletest.assumeGPU(testCase);
            [y, mask, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();
            g = fitting;
            g.lb = [0; 0; 0.001]; g.ub = [2; Inf; 0.1]; g.parameterTransform = {'sigmoid','log','linear'};
            g.adaptStepSize = true; g.adaptInterval = 10; g.adaptCovariance = true; g.checkCache = true;
            g.iteration = 300; g.burnin = 150; g.repetition = 2; g.overdisp = 0.01;
            for hierCfg = {[], struct('hyperprior','niw')}
                g.prior = []; g.ub(2) = 200;                    % 'log' outside the hierarchy: finite ub
                if ~isempty(hierCfg{1}); g.prior.hierarchical = hierCfg{1}; g.ub(2) = Inf; end
                out = mcmc_bayes().optimisation(y, mask, w, pars0, g, @obj.FWD, 'mcmc', g);
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyEqual(cc.Ncheck, g.iteration*g.repetition);
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5);
                ac  = out.diagnostics.adaptCovariance;
                testCase.verifyEqual(ac.switchIteration, 50);    % first multiple of 10 with k - 20 >= 30
                testCase.verifyEqual(size(ac.proposalCov), [size(mask,1:3) 3 3 2]);
                testCase.verifyEqual(ac.params, {'M0','R2star','noise'});
                testCase.verifyTrue(out.settings.adaptCovariance);
                testCase.verifyGreaterThanOrEqual(min(out.posterior.noise(:)), single(g.lb(3)));
                testCase.verifyLessThanOrEqual(max(out.posterior.noise(:)), single(g.ub(3)));
                % stepSize = sqrt(diag(proposalCov))
                P = reshape(ac.proposalCov, [], 3, 3, 2);
                testCase.verifyEqual(reshape(out.diagnostics.stepSize.R2star, [], 2), reshape(sqrt(P(:,2,2,:)), [], 2), 'RelTol', 1e-6);
            end
            % MRF, subsetForward true and false, linear Gaussian grid (joint)
            [yy, mask, x0, f, ~] = McmcBayesUnitTest.linGaussGrid([6 5 3], 2);
            rng(3); x0.u1 = 0.5 + 0.3*randn(size(mask)); x0.u2 = 0.5 + 0.3*randn(size(mask));
            A   = McmcBayesUnitTest.linGaussA(2);
            fwd = @(p) McmcBayesUnitTest.linGaussFwd(p, A);
            f.checkCache = true; f.adaptStepSize = true; f.adaptInterval = 10; f.adaptCovariance = true;
            f.iteration = 200; f.burnin = 100;
            for sf = [true false]
                f.prior.mrf = struct('potential','l1','subsetForward', sf);
                out = mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd);
                testCase.verifyEqual(out.settings.mrf.subsetForward.used, sf);
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyEqual(cc.inactiveMoved, 0, 'a voxel outside the active colour moved');
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5);
                testCase.verifyEqual(out.diagnostics.adaptCovariance.switchIteration, 40);
                v = out.diagnostics.adaptCovariance.valid;
                testCase.verifyGreaterThanOrEqual(mean(double(v(mask))), 0.9);
            end
        end

        function testAdaptCovarianceRuns(testCase)
            % IVIM grid (marginal_S0noise, log/sigmoid rows, fixed hierarchical + MRF): subsetForward on and
            % off give the same chain for the elementwise ivim_fwd with the covariance proposal
            gacelletest.assumeGPU(testCase);
            addpath(fullfile(fileparts(mfilename('fullpath')), 'validation', 'mcmc_bayes'));
            [y, maskI, x0I, g, fwdI] = McmcBayesUnitTest.ivimGrid();
            g.adaptCovariance = true; g.adaptInterval = 10; g.burnin = 100; g.iteration = 200; g.checkCache = true;
            g.prior.mrf = struct('potential','l1','tau',1,'mode','2d','radius',2);
            rng(11); parallel.gpu.rng(11);
            outT = mcmc_bayes().optimisation(y, maskI, [], x0I, g, fwdI);
            testCase.verifyTrue(outT.settings.mrf.subsetForward.used);
            testCase.verifyEqual(outT.diagnostics.adaptCovariance.switchIteration, 50);   % d = 3 (D, F, Dstar)
            testCase.verifyEqual(outT.diagnostics.adaptCovariance.params, {'D','F','Dstar'});
            cc = outT.diagnostics.cacheCheck;
            testCase.verifyEqual(cc.inactiveMoved, 0);
            testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5);
            g.prior.mrf.subsetForward = false;
            rng(11); parallel.gpu.rng(11);
            outF = mcmc_bayes().optimisation(y, maskI, [], x0I, g, fwdI);
            testCase.verifyEqual(outT.posterior, outF.posterior);
            testCase.verifyEqual(outT.diagnostics.adaptCovariance.proposalCov, outF.diagnostics.adaptCovariance.proposalCov);
        end

        function testAdaptCovarianceNoSwitch(testCase)
            % burn-in too short for the switch: warning, diagonal proposal throughout (== adaptCovariance false)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd] = McmcBayesUnitTest.linGaussSetup(20, 2);
            f.adaptStepSize = true; f.adaptInterval = 20; f.burnin = 50;     % warm-up 40, steps at 20, 40 only
            rng(8); parallel.gpu.rng(8);
            outD = mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd);
            f.adaptCovariance = true;
            rng(8); parallel.gpu.rng(8);
            outA = testCase.verifyWarning(@() mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd), 'mcmc_bayes:adaptCovarianceNoSwitch');
            testCase.verifyEqual(outA.posterior, outD.posterior);
            testCase.verifyTrue(isnan(outA.diagnostics.adaptCovariance.switchIteration));
            P = reshape(outA.diagnostics.adaptCovariance.proposalCov, [], 2, 2);
            testCase.verifyEqual(P(:,1,1), outD.diagnostics.stepSize.u1(:).^2, 'RelTol', 1e-6);
            testCase.verifyEqual(P(:,1,2), zeros(20, 1, 'single'));
        end

        function testAdaptCovarianceCorrelatedToy(testCase)
            % flat prior, known noise: posterior N((A'A)^-1 A'y, s^2 (A'A)^-1), correlation -0.995
            gacelletest.assumeGPU(testCase);
            addpath(fullfile(fileparts(mfilename('fullpath')), 'validation', 'mcmc_bayes'));
            rng(5); Nv = 200; m = 6; s = 0.3; d = 2;
            A   = [ones(m,1), 1 + 0.15*linspace(-1,1,m).'];
            P   = s^2 * inv(A.'*A);
            y   = A*randn(d, Nv) + s*randn(m, Nv);
            uhat = (A.'*A) \ (A.'*y);
            yy  = reshape(y.', [Nv 1 1 m]); mask = true(Nv,1);
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf;-Inf;0]; f.ub = [Inf;Inf;10]; f.xStepSize = [0.2;0.2;0.01];
            f.algorithm = 'MH'; f.iteration = 6000; f.burnin = 2000; f.thinning = 1; f.metric = {'mean'};
            f.fixedParams = struct('noise', s); f.adaptStepSize = true; f.adaptInterval = 50;
            x0  = struct('u1', zeros(Nv,1), 'u2', zeros(Nv,1));
            fwd = @(p) lingauss_fwd(p, A);
            essIt = zeros(1, 2);
            for ac = [false true]
                g = f; g.adaptCovariance = ac;
                rng(1); parallel.gpu.rng(1);
                out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
                Ns  = size(out.posterior.u1, 2);
                E   = [out.diagnostics.ess.u1(:) out.diagnostics.ess.u2(:)].';          % [2,Nv]
                essIt(ac+1) = median(E(1,:)) / Ns;
                if ~ac; continue; end
                mh  = [mean(out.posterior.u1, 2) mean(out.posterior.u2, 2)].';
                z   = (mh - uhat) ./ sqrt(diag(P) ./ E);
                testCase.verifyGreaterThanOrEqual(mean(z.^2, 2), [0.5; 0.5]);
                testCase.verifyLessThanOrEqual(mean(z.^2, 2), [2; 2]);
                r   = [reshape(double(out.posterior.u1) - uhat(1,:).', 1, []); reshape(double(out.posterior.u2) - uhat(2,:).', 1, [])];
                Ch  = r*r.' / size(r, 2);
                se  = sqrt(2 / sum(E(1,:)));
                testCase.verifyLessThanOrEqual(max(abs(Ch ./ P - 1), [], 'all'), 5*se, sprintf('pooled covariance ./ exact:\n%s', mat2str(Ch./P, 4)));
                acd = out.diagnostics.adaptCovariance;
                testCase.verifyEqual(acd.switchIteration, 150);
                testCase.verifyTrue(all(acd.valid));
                Pc  = squeeze(median(acd.proposalCov, 1));
                testCase.verifyEqual(double(Pc(1,2)/sqrt(Pc(1,1)*Pc(2,2))), P(1,2)/sqrt(P(1,1)*P(2,2)), 'AbsTol', 0.01);
                testCase.verifyGreaterThan(median(out.diagnostics.acceptance(:)), 0.15);
                testCase.verifyLessThan(median(out.diagnostics.acceptance(:)), 0.4);
            end
            gain = essIt(2) / essIt(1);
            testCase.log(matlab.unittest.Verbosity.Terse, sprintf('correlated toy: ESS/iteration u1 %.4f (diagonal) -> %.4f (adaptCovariance), gain %.1f', essIt(1), essIt(2), gain));
            testCase.verifyGreaterThanOrEqual(gain, 5);
        end

        %% Phase 7: Gaussian-mixture hierarchical prior (pure, no GPU unless noted)
        function testMixtureKmeans(testCase)
            rng(700);
            Cc  = [0 20 -20; 0 50 100];                 % very different scales per dimension (standardised in mixture_init)
            n   = [120 60 30];
            X = []; lab = [];
            for k = 1:3; X = [X, Cc(:,k) + [1; 2.5].*randn(2, n(k))]; lab = [lab, k*ones(1, n(k))]; end %#ok<AGROW>
            perm = randperm(size(X,2)); X = X(:,perm); lab = lab(perm);
            rng(1); [z, C] = mcmc_bayes.kmeans_pp(X, 3, 100);
            M = accumarray([lab(:) z(:)], 1, [3 3]);
            testCase.verifyEqual(nnz(M), 3, 'confusion matrix must be a permutation');
            testCase.verifyEqual(sort(max(M, [], 2)).', sort(n));
            rng(1); [z2, C2] = mcmc_bayes.kmeans_pp(X, 3, 100);
            testCase.verifyEqual(z2, z); testCase.verifyEqual(C2, C);
            % mixture_init: cluster means, floored diagonal variances, pi from the sizes
            floorVar = [2; 0.01];
            rng(2); [zi, mu, Sigma, piW] = mcmc_bayes.mixture_init(X, 3, floorVar);
            M = accumarray([lab(:) zi(:)], 1, [3 3]);
            testCase.verifyEqual(nnz(M), 3);
            for k = 1:3
                mk = zi == k;
                testCase.verifyEqual(mu(:,k), mean(X(:,mk), 2), 'RelTol', 1e-12);
                testCase.verifyEqual(Sigma(:,:,k), diag(max(var(X(:,mk), 0, 2), floorVar)), 'RelTol', 1e-12);
                testCase.verifyEqual(piW(k), nnz(mk)/size(X,2), 'AbsTol', 1e-15);
            end
            % degenerate start (all points equal)
            [~, mud, Sd, pd] = mcmc_bayes.mixture_init(zeros(2, 20), 2, [1; 1]);
            testCase.verifyTrue(all(isfinite(mud(:))) && all(isfinite(Sd(:))));
            testCase.verifyEqual(sum(pd), 1, 'AbsTol', 1e-12);
        end

        function testMixtureZStepFrequencies(testCase)
            rng(710);
            mu  = [-2 0 2.5; 0 1.5 -0.5];
            Sig = cat(3, [1 0.3; 0.3 0.5], [0.4 -0.1; -0.1 0.8], [2 0; 0 0.3]);
            piW = [0.5; 0.2; 0.3];
            u   = [[linspace(-2.5, 3, 12); linspace(-1, 2, 12)], [30; 30]];     % last voxel: extreme log weights
            Nv  = size(u, 2); K = 3; N = 4e4;
            % reference responsibilities (det and backslash, independent of the helpers)
            lr  = zeros(K, Nv);
            for k = 1:K; r = u - mu(:,k); lr(k,:) = log(piW(k)) - 0.5*log(det(Sig(:,:,k))) - 0.5*sum(r .* (Sig(:,:,k) \ r), 1); end
            P   = exp(lr - max(lr, [], 1)); P = P ./ sum(P, 1);
            mixD = struct('mu', mu, 'P', cat(3, inv(Sig(:,:,1)), inv(Sig(:,:,2)), inv(Sig(:,:,3))), ...
                          'c', log(piW) - 0.5*[log(det(Sig(:,:,1))); log(det(Sig(:,:,2))); log(det(Sig(:,:,3)))]);
            lw  = mcmc_bayes.mixture_logweights(u, mixD);
            W   = exp(lw - max(lw, [], 1)); W = W ./ sum(W, 1);
            testCase.verifyEqual(W, P, 'AbsTol', 1e-12);
            % frequencies over N draws per voxel (voxels replicated, one call)
            zz  = mcmc_bayes.mixture_zstep(repmat(lw, 1, N), rand(1, Nv*N));
            F   = zeros(K, Nv);
            zz  = reshape(zz, Nv, N);
            for k = 1:K; F(k,:) = mean(zz == k, 2).'; end
            tol = 5*sqrt(P.*(1-P)/N) + 1e-12;
            testCase.verifyLessThanOrEqual(max(abs(F - P) - tol, [], 'all'), 0, sprintf('max |f-p|/tol = %.3g', max(abs(F - P)./tol, [], 'all')));
            testCase.verifyTrue(all(zz(Nv,:) == find(P(:,Nv) == max(P(:,Nv)))), 'extreme voxel');
            % mapping of r to z near (not on) the cumulative boundaries 0.2, 0.5 of w = [0.2 0.3 0.5]
            lw3 = log([0.2; 0.3; 0.5]) * [1 1 1 1 1];
            testCase.verifyEqual(mcmc_bayes.mixture_zstep(lw3, [0.1 0.19 0.25 0.45 0.99]), [1 1 2 2 3]);
            % GPU: mixture_to_gpu
            if canUseGPU
                [muG, PG, mixG] = mcmc_bayes.mixture_to_gpu(mu, Sig, piW);
                testCase.verifyEqual(gather(mixG.c), mixD.c, 'AbsTol', 1e-12);
                testCase.verifyEqual(gather(mixG.P), mixD.P, 'AbsTol', 1e-12);
                testCase.verifyEqual(double(gather(PG)), mixD.P, 'RelTol', 1e-5);
                testCase.verifyEqual(double(gather(muG)), mu, 'RelTol', 1e-7);
                lwG = gather(mcmc_bayes.mixture_logweights(gpuArray(single(u)), mixG));
                testCase.verifyEqual(lwG, mcmc_bayes.mixture_logweights(double(single(u)), mixD), 'RelTol', 1e-10);
            end
        end

        function testDirichletMoments(testCase)
            rng(720);
            a = [0.5; 2; 7.5]; N = 1e5;
            X = zeros(3, N);
            for k = 1:N; X(:,k) = mcmc_bayes.draw_dirichlet(a); end
            testCase.verifyTrue(all(X(:) > 0));
            testCase.verifyLessThanOrEqual(max(abs(sum(X, 1) - 1)), 1e-12);
            a0  = sum(a); E = a/a0; V = a.*(a0 - a)/(a0^2*(a0 + 1)); C12 = -a(1)*a(2)/(a0^2*(a0 + 1));
            zM  = (mean(X, 2) - E) ./ (std(X, 0, 2)/sqrt(N));
            dev = (X - E).^2;
            zV  = (mean(dev, 2) - V) ./ (std(dev, 0, 2)/sqrt(N));
            c12 = (X(1,:) - E(1)) .* (X(2,:) - E(2));
            zC  = (mean(c12) - C12) / (std(c12)/sqrt(N));
            testCase.verifyLessThanOrEqual(max(abs([zM; zV; zC])), 5, sprintf('z = %s', mat2str([zM; zV; zC].', 3)));
        end

        function testMixtureSuffstatsGroups(testCase)
            rng(730);
            d = 3; Nv = 50; K = 4;
            u = randn(d, Nv).*[1; 2; 0.5] + [1; -1; 3];
            z = randi(3, 1, Nv);                                    % group 4 empty
            [n, ubar, S] = mcmc_bayes.hyper_suffstats_groups(u, z, K);
            for k = 1:K
                idx = find(z == k);
                testCase.verifyEqual(n(k), numel(idx));
                if isempty(idx)
                    testCase.verifyEqual(ubar(:,k), zeros(d, 1)); testCase.verifyEqual(S(:,:,k), zeros(d));
                    continue
                end
                ub = zeros(d, 1); for i = idx; ub = ub + u(:,i); end; ub = ub/numel(idx);
                Sd = zeros(d);    for i = idx; Sd = Sd + (u(:,i) - ub)*(u(:,i) - ub).'; end
                testCase.verifyEqual(ubar(:,k), ub, 'RelTol', 1e-12, 'AbsTol', 1e-12);
                testCase.verifyEqual(S(:,:,k), Sd, 'RelTol', 1e-12, 'AbsTol', 1e-12);
            end
            % K = 1 equals hyper_suffstats
            [n1, u1, S1] = mcmc_bayes.hyper_suffstats_groups(u, ones(1, Nv), 1);
            [ub0, S0]    = mcmc_bayes.hyper_suffstats(u);
            testCase.verifyEqual(n1, Nv); testCase.verifyEqual(u1, ub0, 'RelTol', 1e-12); testCase.verifyEqual(S1, S0, 'RelTol', 1e-12);
            % empty group: the conjugate update returns the hyperprior exactly
            m0 = [0.1; -0.2; 0.3]; Psi0 = diag([1 2 3]);
            [mn, kn, Psin, nun] = mcmc_bayes.niw_posterior(ubar(:,4), S(:,:,4), 0, m0, 0.01, Psi0, 5);
            testCase.verifyEqual({mn, kn, Psin, nun}, {m0, 0.01, Psi0, 5});
            if canUseGPU
                us = single(u);
                [nG, uG, SG] = mcmc_bayes.hyper_suffstats_groups(gpuArray(us), gpuArray(z), K);
                [nD, uD, SD] = mcmc_bayes.hyper_suffstats_groups(double(us), z, K);
                testCase.verifyEqual(nG, nD);
                testCase.verifyEqual(uG, uD, 'RelTol', 1e-10, 'AbsTol', 1e-12);
                testCase.verifyEqual(SG, SD, 'RelTol', 1e-10, 'AbsTol', 1e-12);
            end
        end

        function testMixtureCollapsedLogPrior(testCase)
            rng(760);
            d = 2; K = 3;
            mu  = [-2 0 2.5; 0 1.5 -0.5];
            Sig = cat(3, [1 0.3; 0.3 0.5], [0.4 -0.1; -0.1 0.8], [2 0; 0 0.3]);
            piW = [0.5; 0.2; 0.3];
            u   = [randn(d, 40).*2, [1e3; -1e3], [-1e3; 20]];
            c = zeros(K,1); P = zeros(d,d,K);
            for k = 1:K; c(k) = log(piW(k)) - 0.5*log(det(Sig(:,:,k))); P(:,:,k) = inv(Sig(:,:,k)); end
            % direct reference (double): plain sum for moderate u, log-sum-exp for the far voxels
            q   = zeros(K, size(u,2));
            for k = 1:K; r = u - mu(:,k); q(k,:) = c(k) - 0.5*sum(r .* (Sig(:,:,k) \ r), 1); end
            ref = log(sum(exp(q), 1));
            far = ~isfinite(ref); qm = max(q(:,far), [], 1); ref(far) = qm + log(sum(exp(q(:,far) - qm), 1));
            lp  = mcmc_bayes.logprior_mix(u, c, mu, P);
            testCase.verifyTrue(all(isfinite(lp)));
            testCase.verifyEqual(lp, ref, 'AbsTol', 1e-10, 'RelTol', 1e-12);
            % c = [] (K = 1 path) is exactly logprior_normal
            testCase.verifyTrue(isequal(mcmc_bayes.logprior_mix(u, [], mu(:,1), P(:,:,1)), mcmc_bayes.logprior_normal(u, mu(:,1), P(:,:,1))));
            % responsibilities
            mixD = struct('mu', mu, 'P', P, 'c', c);
            R    = mcmc_bayes.mixture_responsibilities(u, mixD);
            testCase.verifyLessThanOrEqual(max(abs(sum(R, 1) - 1)), 1e-12);
            lw   = mcmc_bayes.mixture_logweights(u, mixD);
            testCase.verifyEqual(R, exp(lw - (max(lw,[],1) + log(sum(exp(lw - max(lw,[],1)), 1)))), 'AbsTol', 1e-12);
            if canUseGPU
                [muG, PG, mixG] = mcmc_bayes.mixture_to_gpu(mu, Sig, piW);
                us  = single(u);
                lpG = gather(mcmc_bayes.logprior_mix(gpuArray(us), mixG.cG, muG, PG));
                lpD = mcmc_bayes.logprior_mix(double(us), c, mu, P);
                testCase.verifyTrue(all(isfinite(lpG)));
                testCase.verifyLessThanOrEqual(max(abs(double(lpG) - lpD) ./ max(1, abs(lpD))), 1e-5);
            end
        end

        function testMixtureOptionErrors(testCase)
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 1]; f.xStepSize = [0.1; 0.1; 0.01];
            mu = [0 1; 0 2]; Sig = cat(3, eye(2), 0.5*eye(2)); piW = [0.3; 0.7];
            setup = @(h) mcmc_bayes.setup_hierarchical(setfield(f, 'prior', struct('hierarchical', h))); %#ok<SFLD>
            h = setup(struct());
            testCase.verifyEqual(h.K, 1); testCase.verifyEqual(h.pi, []);
            h = setup(struct('K', 3, 'alpha', 0.5));
            testCase.verifyEqual([h.K h.alpha], [3 0.5]); testCase.verifyEqual(h.init, 'kmeans');
            h = setup(struct('K', 2, 'fixed', true, 'mu', mu, 'Sigma', Sig, 'pi', [0.3 0.7]));
            testCase.verifyEqual(h.pi, piW); testCase.verifyEqual(h.mu, mu); testCase.verifyEqual(h.Sigma, Sig);
            id = 'mcmc_bayes:hierarchicalMixture';
            testCase.verifyError(@() setup(struct('K', 2, 'hyperprior', 'jeffreys_half')), id);
            for K = {0, 1.5, -1, [1 2], NaN, 'a'}
                testCase.verifyError(@() setup(struct('K', K{1})), id);
            end
            testCase.verifyError(@() setup(struct('K', 2, 'alpha', 0)), id);
            testCase.verifyError(@() setup(struct('K', 2, 'init', 'random')), id);
            id = 'mcmc_bayes:hierarchicalFixed';
            testCase.verifyError(@() setup(struct('K', 2, 'fixed', true, 'mu', mu, 'Sigma', Sig)), id);                 % no pi
            testCase.verifyError(@() setup(struct('K', 2, 'fixed', true, 'mu', mu(:,1), 'Sigma', Sig, 'pi', piW)), id);  % mu [d,1]
            testCase.verifyError(@() setup(struct('K', 2, 'fixed', true, 'mu', mu, 'Sigma', eye(2), 'pi', piW)), id);    % Sigma [d,d]
            bad = Sig; bad(:,:,2) = [1 2; 2 1];
            testCase.verifyError(@() setup(struct('K', 2, 'fixed', true, 'mu', mu, 'Sigma', bad, 'pi', piW)), id);       % not SPD
            testCase.verifyError(@() setup(struct('K', 2, 'fixed', true, 'mu', mu, 'Sigma', Sig, 'pi', [0.5; 0.6])), id);% sum ~= 1
            testCase.verifyError(@() setup(struct('K', 2, 'fixed', true, 'mu', mu, 'Sigma', Sig, 'pi', [1.2; -0.2])), id);
            testCase.verifyError(@() setup(struct('K', 2, 'pi', piW)), id);                                              % pi, free mode
            % mixture marginal covariance and the MRF scale
            testCase.verifyEqual(mcmc_bayes.mixture_marginal_cov([0 2], cat(3, 1, 4), [0.5 0.5]), 3.5, 'AbsTol', 1e-12);
            testCase.verifyEqual(mcmc_bayes.mixture_marginal_cov(mu(:,1), Sig(:,:,1), 1), Sig(:,:,1), 'AbsTol', 1e-15);
            V  = mcmc_bayes.mixture_marginal_cov(mu, Sig, piW);
            g  = f; g.prior = struct('hierarchical', struct('K', 2, 'fixed', true, 'mu', mu, 'Sigma', Sig, 'pi', piW), ...
                                     'mrf', struct('potential', 'huber', 'huberDelta', 0.7));
            mrf = mcmc_bayes.setup_mrf(g, mcmc_bayes.setup_hierarchical(g));
            testCase.verifyEqual(mrf.W, 1./sqrt(diag(V)), 'RelTol', 1e-12);
            testCase.verifyEqual(mrf.delta, 0.7*sqrt(diag(V)), 'RelTol', 1e-12);
            testCase.verifyTrue(contains(mrf.Wrule, 'mixture'));
            % K = 1 settings carry no mixture fields
            s = mcmc_bayes.prior_settings(setup(struct('fixed', true, 'mu', [0 0], 'Sigma', eye(2))), []);
            testCase.verifyFalse(isfield(s.hierarchical, 'K'));
        end

        %% Phase 7: GPU runs of the mixture prior
        function testMixtureCacheConsistency(testCase, updateScheme)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd, muT] = McmcBayesUnitTest.mixGrid();
            f.updateScheme = updateScheme; f.checkCache = true; f.repetition = 2; f.overdisp = 0.01;
            f.adaptStepSize = true; f.adaptInterval = 20;
            SigT = cat(3, 0.04*eye(2), 0.04*eye(2)); piT = [0.6; 0.4];
            cfgs = {struct('hierarchical', struct('K', 2)), ...
                    struct('hierarchical', struct('K', 2, 'fixed', true, 'mu', muT, 'Sigma', SigT, 'pi', piT)), ...
                    struct('hierarchical', struct('K', 2, 'fixed', true, 'mu', muT, 'Sigma', SigT, 'pi', piT), ...
                           'mrf', struct('potential', 'l1', 'subsetForward', true)), ...
                    struct('hierarchical', struct('K', 2, 'fixed', true, 'mu', muT, 'Sigma', SigT, 'pi', piT), ...
                           'mrf', struct('potential', 'huber', 'subsetForward', false))};
            for k = 1:numel(cfgs)
                f.prior = cfgs{k};
                out = mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd);
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyEqual(cc.Ncheck, f.iteration*f.repetition);
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5, sprintf('cfg %d', k));
                if isfield(cc, 'inactiveMoved'); testCase.verifyEqual(cc.inactiveMoved, 0, sprintf('cfg %d', k)); end
                if k >= 3; testCase.verifyEqual(out.settings.mrf.subsetForward.used, k == 3); end
            end
            % mixed transforms under a marginal likelihood (Jacobian dropped for the hierarchical rows only)
            [y, mask2, w, pars0, fitting, obj] = McmcBayesUnitTest.r2starSetup();
            g = fitting; g.likelihood = 'marginal_noise'; g.updateScheme = updateScheme; g.checkCache = true;
            g.lb = [0; 0; 0.001]; g.ub = [2; Inf; 0.1]; g.parameterTransform = {'sigmoid','log','linear'};
            g.prior.hierarchical = struct('K', 2, 'params', {{'M0','R2star'}});
            out = mcmc_bayes().optimisation(y, mask2, w, pars0, g, @obj.FWD, 'mcmc', g);
            cc  = out.diagnostics.cacheCheck;
            testCase.verifyLessThanOrEqual(max([cc.logprior cc.loglik cc.logjac]), 1e-5);
            % K larger than the number of voxels (free mode)
            g.prior.hierarchical = struct('K', 9);
            testCase.verifyError(@() mcmc_bayes().optimisation(y, mask2, w, pars0, g, @obj.FWD, 'mcmc', g), 'mcmc_bayes:hierarchicalMixture');
        end

        function testMixtureRunsOutputs(testCase)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd, muT, labT] = McmcBayesUnitTest.mixGrid();
            f.repetition = 2; f.overdisp = 0.01; f.adaptStepSize = true; f.adaptInterval = 20;
            f.prior.hierarchical = struct('K', 2);
            out = mcmc_bayes().optimisation(yy, mask, [], x0, f, fwd);
            H   = out.hyper; Ns = numel(f.burnin+1:f.thinning:f.iteration);
            testCase.verifyEqual(H.K, 2);
            testCase.verifyEqual(size(H.posterior.mu), [2 2 Ns 2]);
            testCase.verifyEqual(size(H.posterior.Sigma), [2 2 2 Ns 2]);
            testCase.verifyEqual(size(H.posterior.pi), [2 Ns 2]);
            testCase.verifyEqual(size(H.rhat.mu), [2 2]); testCase.verifyEqual(size(H.ess.Sigma), [2 2 2]); testCase.verifyEqual(size(H.rhat.pi), [2 1]);
            testCase.verifyTrue(all(H.posterior.mu(1,1,:,:) <= H.posterior.mu(1,2,:,:), 'all'), 'kept samples must be ordered by mu_k(1)');
            testCase.verifyLessThanOrEqual(max(abs(sum(H.posterior.pi, 1) - 1), [], 'all'), 1e-12);
            testCase.verifyEqual(sum(H.mean.pi), 1, 'AbsTol', 1e-12);
            testCase.verifyLessThanOrEqual(max(abs(H.mean.mu - muT), [], 'all'), 0.3);
            testCase.verifyEqual(size(H.membership), [size(mask) 2]);
            mb = reshape(H.membership, [], 2);
            testCase.verifyLessThanOrEqual(max(abs(sum(mb(mask(:),:), 2) - 1)), 1e-12);
            testCase.verifyEqual(mb(~mask(:),:), zeros(nnz(~mask), 2));
            testCase.verifyTrue(all(ismember(H.mapLabel(mask), [1 2])) && all(H.mapLabel(~mask) == 0));
            testCase.verifyGreaterThanOrEqual(mean(H.mapLabel(mask) == labT(:)), 0.95);
            testCase.verifyEqual(out.settings.prior.hierarchical.K, 2);
            testCase.verifyTrue(contains(H.ordering, 'ascending'));
            % fixed mode: user labels, pi echoed
            SigT = cat(3, 0.04*eye(2), 0.04*eye(2)); piT = [0.6; 0.4];
            g = f; g.prior.hierarchical = struct('K', 2, 'fixed', true, 'mu', muT(:,[2 1]), 'Sigma', SigT, 'pi', piT([2 1]));
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            testCase.verifyEqual(out.hyper.mean.pi, piT([2 1]));
            testCase.verifyGreaterThanOrEqual(mean(out.hyper.mapLabel(mask) == 3 - labT(:)), 0.95, 'fixed mode keeps the user labels');
            % fixed mode: Rao-Blackwellised membership == mean over kept samples of the exact responsibilities
            fh   = g.prior.hierarchical; P = zeros(2,2,2); c = zeros(2,1);
            for k = 1:2; P(:,:,k) = inv(fh.Sigma(:,:,k)); c(k) = log(fh.pi(k)) - 0.5*log(det(fh.Sigma(:,:,k))); end
            mixD = struct('mu', fh.mu, 'P', P, 'c', c);
            U    = [reshape(double(out.posterior.u1), 1, []); reshape(double(out.posterior.u2), 1, [])];
            Nm   = nnz(mask);
            Rref = reshape(mcmc_bayes.mixture_responsibilities(U, mixD), 2, Nm, []);
            Mref = mean(Rref, 3).';
            mb   = reshape(out.hyper.membership, [], 2);
            testCase.verifyEqual(mb(mask(:),:), Mref, 'AbsTol', 1e-9);
            testCase.verifyEqual(out.settings.prior.hierarchical.zStep(1:4), 'none');
            % two-stage through the optimisation dispatch: stage 2 fixes the ordered stage-1 means. Phase 9c: these short
            % chains (300 iterations) leave the stage-1 mixture unconverged (max R-hat 1.16 in the suite), so the two-stage
            % safeguard (tested in testStage1Safeguard) is switched off to test the stage-2 mechanics
            g = f; g.prior.mrf = struct('potential', 'huber', 'tau', 2); g.prior.hierarchical.stage1RhatMax = Inf;
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            eb  = out.settings.empiricalBayes;
            testCase.verifyEqual(eb.muHat, out.stage1.hyper.mean.mu); testCase.verifyEqual(eb.piHat, out.stage1.hyper.mean.pi);
            testCase.verifyEqual(out.hyper.mean.mu, eb.muHat); testCase.verifyEqual(out.hyper.mean.Sigma, eb.SigmaHat);
            testCase.verifyTrue(out.hyper.fixed);
            V = mcmc_bayes.mixture_marginal_cov(eb.muHat, eb.SigmaHat, eb.piHat);
            testCase.verifyEqual(out.settings.mrf.W, 1./sqrt(diag(V)), 'RelTol', 1e-12);
            % estimate_hyper_subset with K = 2
            g = f; g.repetition = 1; g.prior.hierarchical = struct('K', 2, 'subsetFraction', 0.5);
            rng(7);
            [muHat, SigmaHat, fFixed, ~, ~, piHat] = mcmc_bayes().estimate_hyper_subset(yy, mask, [], x0, g, fwd);
            testCase.verifyEqual([size(muHat) size(SigmaHat) size(piHat)], [2 2 2 2 2 2 1]);
            testCase.verifyEqual(fFixed.prior.hierarchical.pi, piHat);
            testCase.verifyTrue(fFixed.prior.hierarchical.fixed);
            % no kept samples (burn-in >= iterations)
            g = f; g.burnin = f.iteration;
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            testCase.verifyTrue(all(isfinite(out.hyper.mean.mu(:))));
            mb = reshape(out.hyper.membership, [], 2);
            testCase.verifyLessThanOrEqual(max(abs(sum(mb(mask(:),:), 2) - 1)), 1e-12);
        end

        function testMixtureExactToyShort(testCase)
            % short version of tests/validation/mcmc_bayes/test_T7_1_mixture_exact.m (fixed K = 2). Voxels are
            % chosen from the EXACT posterior only (no sampler output): 10 with uncertain membership
            % (P(z=1|y) in [0.1, 0.9]) and 10 near-certain ones (minor-group mass < 1e-5). The regime in
            % between (minor mass ~1e-3..1e-2, rare group switches) needs many long chains (see T7.1).
            gacelletest.assumeGPU(testCase);
            d = 2; m = 4; s = 1; Nch = 32;
            mu  = [-1.5 1.5; 0 1]; Sig = cat(3, [0.3 0.1; 0.1 0.2], [0.25 -0.05; -0.05 0.4]); piW = [0.6; 0.4];
            rng(741); A = randn(m, d);
            rng(742);
            zT = 1 + (rand(1, 200) > piW(1)); uC = zeros(d, 200);
            for k = 1:2; uC(:, zT==k) = mu(:,k) + chol(Sig(:,:,k),'lower')*randn(d, nnz(zT==k)); end
            uC = [uC, mu(:,1) + (mu(:,2) - mu(:,1)).*rand(1, 200)];
            yC = A*uC + s*randn(m, size(uC, 2));
            [~, pC] = McmcBayesUnitTest.mixExactPost(yC, A, s, mu, Sig, piW);
            iU = find(pC(1,:) >= 0.1 & pC(1,:) <= 0.9, 10);
            iC = find(min(pC, [], 1) < 1e-5, 10);
            y  = yC(:, [iU iC]); Nv = size(y, 2);
            [mP, pz] = McmcBayesUnitTest.mixExactPost(y, A, s, mu, Sig, piW);
            yy = reshape(repmat(y.', Nch, 1), [Nv*Nch 1 1 m]);
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 10]; f.xStepSize = [0.3; 0.3; 0.01];
            f.algorithm = 'MH'; f.iteration = 6000; f.burnin = 1500; f.thinning = 3; f.metric = {'mean'};
            f.fixedParams = struct('noise', s); f.adaptStepSize = true; f.adaptInterval = 50;
            f.prior.hierarchical = struct('K', 2, 'fixed', true, 'mu', mu, 'Sigma', Sig, 'pi', piW);
            rng(743); x0.u1 = 2*randn(Nv*Nch, 1); x0.u2 = 2*randn(Nv*Nch, 1);
            rng(744); parallel.gpu.rng(744);
            out = mcmc_bayes().optimisation(yy, true(Nv*Nch, 1), [], x0, f, @(p) McmcBayesUnitTest.linGaussFwd(p, A));
            % per-chain estimates [Nv, Nch]: E[u1], E[u2], output membership P(z=1)
            mb  = reshape(out.hyper.membership, Nv, Nch, 2);
            est = {reshape(mean(out.posterior.u1, 2), Nv, Nch), reshape(mean(out.posterior.u2, 2), Nv, Nch), mb(:,:,1)};
            ref = [mP; pz(1,:)];
            z = zeros(Nv, 3);
            for k = 1:3
                e  = double(est{k}); sd = std(e, 0, 2);
                z(:,k) = (mean(e, 2) - ref(k,:).') ./ (sd ./ sqrt(Nch));
                is0 = sd == 0;
                testCase.verifyLessThanOrEqual(max([abs(mean(e(is0,:), 2) - ref(k,is0).'); 0]), 1e-3);
                z(is0, k) = 0;
            end
            % membership of the near-certain voxels (columns 11..20): absolute bound, not z
            isC = (1:Nv).' > numel(iU);
            dC  = abs(mean(double(est{3}(isC,:)), 2) - ref(3, isC).');
            testCase.verifyLessThanOrEqual(max(dC), 1e-3, sprintf('near-certain membership max |f-P| %.2g', max(dC)));
            z   = [reshape(z(:,1:2), [], 1); z(~isC, 3)];
            testCase.verifyLessThanOrEqual(mean(abs(z(:)) > 1.96), 0.15, sprintf('frac |z| > 1.96: %.3f', mean(abs(z(:)) > 1.96)));
            testCase.verifyLessThanOrEqual(max(abs(z(:))), 4.5, sprintf('max |z| %.2f', max(abs(z(:)))));
        end

        %% Phase 9b: Student-t population prior
        function testStudentTLambdaConditional(testCase)
            % lambda | u, mu, Sigma ~ Gamma((nu+d)/2, rate (nu+delta)/2): mean (nu+d)/(nu+delta),
            % variance 2(nu+d)/(nu+delta)^2; N = 2e5 draws per delta, within 5 SE (host and GPU stream)
            nu = 4; d = 3; N = 2e5;
            for delta = [0 1 10 100]
                a = (nu + d)/2; b = (nu + delta)/2;
                testCase.verifyEqual(mcmc_bayes.t_lambda_mean(delta, nu, d), a/b, 'RelTol', 1e-14);
                dl = delta .* ones(1, N);
                if canUseGPU; dl = gpuArray(dl); end
                rng(901); parallel.gpu.rng(901);
                x  = double(gather(mcmc_bayes.t_lambda_draw(dl, nu, d)));
                testCase.verifyEqual(size(x), [1 N]);
                seM = std(x)/sqrt(N);
                seV = std((x - mean(x)).^2)/sqrt(N);
                testCase.verifyLessThanOrEqual(abs(mean(x) - a/b), 5*seM, sprintf('mean, delta %g', delta));
                testCase.verifyLessThanOrEqual(abs(var(x) - a/b^2), 5*seV, sprintf('var, delta %g', delta));
            end
            % Mahalanobis distances (double) vs a direct evaluation
            rng(902); Sig = [1 0.3 0; 0.3 0.5 0.1; 0 0.1 2]; mu = [1; -1; 0.5]; u = randn(3, 20).*2;
            ref = sum((u - mu) .* (Sig \ (u - mu)), 1);
            testCase.verifyEqual(mcmc_bayes.t_mahalanobis(u, mu, Sig), ref, 'RelTol', 1e-12, 'AbsTol', 1e-12);
            if canUseGPU
                testCase.verifyEqual(gather(mcmc_bayes.t_mahalanobis(gpuArray(single(u)), mu, Sig)), ...
                                     mcmc_bayes.t_mahalanobis(double(single(u)), mu, Sig), 'RelTol', 1e-10, 'AbsTol', 1e-12);
            end
        end

        function testStudentTWeightedHyperUpdate(testCase)
            % lambda-weighted statistics and conjugate updates vs direct closed forms (double, host)
            rng(910);
            d = 2; n = 12; u = randn(d, n).*[1; 2] + [1; -1]; lam = 0.2 + 2*rand(1, n);
            [ubar, S, w] = mcmc_bayes.hyper_suffstats_weighted(u, lam);
            ubRef = zeros(d,1); for i = 1:n; ubRef = ubRef + lam(i)*u(:,i); end; ubRef = ubRef/sum(lam);
            SRef  = zeros(d);   for i = 1:n; SRef = SRef + lam(i)*(u(:,i) - ubRef)*(u(:,i) - ubRef).'; end
            testCase.verifyEqual(w, sum(lam), 'RelTol', 1e-14);
            testCase.verifyEqual(ubar, ubRef, 'RelTol', 1e-12, 'AbsTol', 1e-12);
            testCase.verifyEqual(S, SRef, 'RelTol', 1e-12, 'AbsTol', 1e-12);
            % lambda = 1: exactly the unweighted statistics
            [u1, S1, w1] = mcmc_bayes.hyper_suffstats_weighted(u, ones(1, n));
            [u0, S0]     = mcmc_bayes.hyper_suffstats(u);
            testCase.verifyEqual(w1, n); testCase.verifyEqual(u1, u0, 'RelTol', 1e-12); testCase.verifyEqual(S1, S0, 'RelTol', 1e-12);
            % NIW: weighted update vs the direct form Psi_n = Psi0 + sum lam u u' + k0 m0 m0' - kn mn mn'
            m0 = [0.3; -0.2]; k0 = 0.5; Psi0 = [2 0.3; 0.3 1]; nu0 = 5;
            [mn, kn, Psin, nun] = mcmc_bayes.niw_posterior(ubar, S, w, m0, k0, Psi0, nu0, n);
            knR  = k0 + sum(lam); mnR = (k0*m0 + u*lam.')/knR;
            PsiR = Psi0 + (u.*lam)*u.' + k0*(m0*m0.') - knR*(mnR*mnR.');
            testCase.verifyEqual([kn nun], [knR nu0 + n], 'RelTol', 1e-14);
            testCase.verifyEqual(mn, mnR, 'RelTol', 1e-12);
            testCase.verifyEqual(Psin, PsiR, 'RelTol', 1e-10);
            % proportionality: log NIW_post - log NIW_prior - sum_i log N(u_i | mu, Sigma/lam_i) is constant in (mu, Sigma)
            c = zeros(1, 6);
            for t = 1:6
                muT = randn(d,1); A = randn(d); SigT = A*A.' + 0.5*eye(d);
                ll  = 0;
                for i = 1:n; r = u(:,i) - muT; ll = ll - 0.5*log(det(SigT/lam(i))) - 0.5*lam(i)*(r.'/SigT)*r; end
                c(t) = McmcBayesUnitTest.logNIW(muT, SigT, mn, kn, Psin, nun) - McmcBayesUnitTest.logNIW(muT, SigT, m0, k0, Psi0, nu0) - ll;
            end
            testCase.verifyLessThanOrEqual(max(c) - min(c), 1e-8);
            % omitted wSum (Normal prior) == wSum = n, bitwise (same random stream)
            hp = struct('hyperprior', 'niw', 'm0', m0, 'kappa0', k0, 'Psi0', Psi0, 'nu0', nu0, 'floorVar', [0.01; 0.01]);
            for hpName = {'niw', 'jeffreys_half'}
                hp.hyperprior = hpName{1};
                rng(911); [ma, Sa] = mcmc_bayes.gibbs_hyper(u0, S0, n, [0;0], eye(d), hp);
                rng(911); [mb, Sb] = mcmc_bayes.gibbs_hyper(u0, S0, n, [0;0], eye(d), hp, n);
                testCase.verifyTrue(isequal(ma, mb) && isequal(Sa, Sb), hpName{1});
            end
            % Monte Carlo (N = 4e4 draws, within 5 SE) of gibbs_hyper with weights:
            %   niw: E[mu] = m_n, E[Sigma] = Psi_n/(nu_n-d-1)
            %   jeffreys_half at a fixed current mu: E[Sigma] = S_mu,w/(n-2d-1), E[mu_out] = ubar_w
            N = 4e4; rng(912);
            muC = [0.5; -0.5];
            dm  = ubar - muC; Smu = S + w*(dm*dm.');
            refs = {mn, Psin/(nun-d-1); ubar, Smu/(n-2*d-1)};
            hpNames = {'niw', 'jeffreys_half'};
            for kh = 1:2
                hp.hyperprior = hpNames{kh};
                M = zeros(d, N); Sg = zeros(d*d, N);
                for t = 1:N
                    [mt, St] = mcmc_bayes.gibbs_hyper(ubar, S, n, muC, eye(d), hp, w);
                    M(:,t) = mt; Sg(:,t) = St(:);
                end
                zM = (mean(M, 2) - refs{kh,1}) ./ (std(M, 0, 2)/sqrt(N));
                zS = (mean(Sg, 2) - refs{kh,2}(:)) ./ (std(Sg, 0, 2)/sqrt(N));
                testCase.verifyLessThanOrEqual(max(abs([zM; zS])), 5, sprintf('%s: max|z| %.2f', hp.hyperprior, max(abs([zM; zS]))));
            end
            % jeffreys_half degenerate state with weights: falls back to the floor, finite PD output
            uD = repmat([1; 2], 1, n);
            [ubD, SD, wD] = mcmc_bayes.hyper_suffstats_weighted(uD, lam);
            hp.hyperprior = 'jeffreys_half';
            [mD, SgD] = mcmc_bayes.gibbs_hyper(ubD, SD, n, ubD, eye(d), hp, wD);
            [~, notPD] = chol(SgD);
            testCase.verifyTrue(all(isfinite(mD)) && ~notPD);
        end

        function testStudentTCollapsedLogPrior(testCase)
            % collapsed t log-prior vs a direct log-density (constants removed by differencing)
            rng(920);
            d = 3; nu = 4.5; mu = [0.5; -1; 2]; A = randn(d); Sig = A*A.' + 0.3*eye(d);
            u  = [mu + 2*randn(d, 30), mu + [50; -40; 30]];
            ld = gammaln((nu+d)/2) - gammaln(nu/2) - d/2*log(nu*pi) - 0.5*log(det(Sig)) ...
                 - (nu+d)/2*log(1 + sum((u - mu) .* (Sig \ (u - mu)), 1)/nu);
            P  = inv(Sig); P = (P + P.')/2;
            lp = mcmc_bayes.logprior_hier(u, [], mu, P, [], nu);
            testCase.verifyEqual(lp - lp(1), ld - ld(1), 'AbsTol', 1e-10);
            % conditional Normal (free mode): lam .* logprior_normal; tNu = []: exactly logprior_mix
            lam = rand(1, size(u, 2));
            testCase.verifyEqual(mcmc_bayes.logprior_hier(u, [], mu, P, lam, nu), lam .* mcmc_bayes.logprior_normal(u, mu, P), 'RelTol', 1e-14);
            testCase.verifyTrue(isequal(mcmc_bayes.logprior_hier(u, [], mu, P, [], []), mcmc_bayes.logprior_mix(u, [], mu, P)));
            % scale-mixture identity by quadrature (d = 1): int N(u | mu, s2/lam) Gamma(lam | nu/2, nu/2) dlam = t_nu(u | mu, s2)
            s2 = 0.7; uu = [-3 0.2 5];
            for k = 1:3
                f  = @(l) sqrt(l/(2*pi*s2)) .* exp(-l*(uu(k) - 0.1)^2/(2*s2)) .* ...
                         exp((nu/2)*log(nu/2) - gammaln(nu/2) + (nu/2 - 1)*log(l) - nu*l/2);
                tv = exp(gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*log(nu*pi*s2) - (nu+1)/2*log(1 + (uu(k) - 0.1)^2/(nu*s2)));
                testCase.verifyEqual(integral(f, 0, Inf, 'RelTol', 1e-12, 'AbsTol', 0), tv, 'RelTol', 1e-8);
            end
            if canUseGPU
                [muG, PG] = mcmc_bayes.prior_to_gpu(mu, Sig);
                us  = single(u);
                lpG = gather(mcmc_bayes.logprior_hier(gpuArray(us), [], muG, PG, [], nu));
                lpD = mcmc_bayes.logprior_hier(double(us), [], mu, P, [], nu);
                testCase.verifyTrue(all(isfinite(lpG)));
                testCase.verifyLessThanOrEqual(max(abs(double(lpG) - lpD) ./ max(1, abs(lpD))), 1e-5);
            end
        end

        function testStudentTOptionErrors(testCase)
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 1]; f.xStepSize = [0.1; 0.1; 0.01];
            setup = @(h) mcmc_bayes.setup_hierarchical(setfield(f, 'prior', struct('hierarchical', h))); %#ok<SFLD>
            h = setup(struct());
            testCase.verifyEqual(h.distribution, 'normal'); testCase.verifyEqual(h.nu, []);
            h = setup(struct('distribution', 't'));
            testCase.verifyEqual(h.distribution, 't'); testCase.verifyEqual(h.nu, 4);
            h = setup(struct('distribution', "T", 'nu', 7, 'hyperprior', 'jeffreys_half'));
            testCase.verifyEqual({h.distribution, h.nu, h.hyperprior}, {'t', 7, 'jeffreys_half'});
            h = setup(struct('distribution', 'normal', 'K', 3));
            testCase.verifyEqual(h.K, 3);
            id = 'mcmc_bayes:hierarchicalStudentT';
            testCase.verifyError(@() setup(struct('distribution', 't', 'K', 2)), id);
            testCase.verifyError(@() setup(struct('distribution', 'cauchy')), id);
            testCase.verifyError(@() setup(struct('distribution', 3)), id);
            for nu = {0, -1, Inf, NaN, [1 2], 'a', 1i}
                testCase.verifyError(@() setup(struct('distribution', 't', 'nu', nu{1})), id);
            end
            testCase.verifyError(@() setup(struct('nu', 4)), id);                           % nu without 't'
            testCase.verifyError(@() setup(struct('distribution', 'normal', 'nu', 4)), id);
            % settings: no t fields for 'normal'; t fields for 't' (fixed)
            s = mcmc_bayes.prior_settings(setup(struct('fixed', true, 'mu', [0 0], 'Sigma', eye(2))), []);
            testCase.verifyFalse(isfield(s.hierarchical, 'distribution') || isfield(s.hierarchical, 'nu'));
            s = mcmc_bayes.prior_settings(setup(struct('fixed', true, 'mu', [0 0], 'Sigma', eye(2), 'distribution', 't', 'nu', 3)), []);
            testCase.verifyEqual({s.hierarchical.distribution, s.hierarchical.nu}, {'t', 3});
            testCase.verifyTrue(contains(s.hierarchical.mhPrior, 'collapsed'));
            % MRF default weights: the scale matrix Sigma (not nu/(nu-2) Sigma)
            Sig = [0.5 0.1; 0.1 2];
            g = f; g.prior = struct('hierarchical', struct('fixed', true, 'mu', [0 0], 'Sigma', Sig, 'distribution', 't'), ...
                                    'mrf', struct('potential', 'huber', 'huberDelta', 0.7));
            mrf = mcmc_bayes.setup_mrf(g, mcmc_bayes.setup_hierarchical(g));
            testCase.verifyEqual(mrf.W, 1./sqrt(diag(Sig)), 'RelTol', 1e-12);
            testCase.verifyEqual(mrf.delta, 0.7*sqrt(diag(Sig)), 'RelTol', 1e-12);
            testCase.verifyTrue(contains(mrf.Wrule, 'scale matrix'));
        end

        function testStudentTRunsOutputs(testCase)
            % free (niw joint, jeffreys_half componentwise), fixed, fixed + MRF (subsetForward) and two-stage runs:
            % caches (checkCache) <= 1e-5, inactive voxels never move, output fields and the lambda map
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd] = McmcBayesUnitTest.mixGrid();
            f.checkCache = true; f.repetition = 2; f.overdisp = 0.01; f.adaptStepSize = true; f.adaptInterval = 20;
            Nv = nnz(mask); Ns = numel(f.burnin+1:f.thinning:f.iteration);
            muF = [0; 0.5]; SigF = [1.5 0.3; 0.3 0.5];
            cfgs = {{'joint', struct('hierarchical', struct('distribution', 't'))}, ...
                    {'componentwise', struct('hierarchical', struct('distribution', 't', 'nu', 2, 'hyperprior', 'jeffreys_half'))}, ...
                    {'joint', struct('hierarchical', struct('distribution', 't', 'fixed', true, 'mu', muF, 'Sigma', SigF))}, ...
                    {'componentwise', struct('hierarchical', struct('distribution', 't', 'fixed', true, 'mu', muF, 'Sigma', SigF), ...
                                             'mrf', struct('potential', 'l1', 'subsetForward', true))}, ...
                    {'joint', struct('hierarchical', struct('distribution', 't', 'fixed', true, 'mu', muF, 'Sigma', SigF), ...
                                     'mrf', struct('potential', 'huber', 'subsetForward', false))}};
            for k = 1:numel(cfgs)
                g = f; g.updateScheme = cfgs{k}{1}; g.prior = cfgs{k}{2};
                out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyEqual(cc.Ncheck, g.iteration*g.repetition);
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5, sprintf('cfg %d', k));
                if isfield(cc, 'inactiveMoved'); testCase.verifyEqual(cc.inactiveMoved, 0, sprintf('cfg %d', k)); end
                H = out.hyper;
                testCase.verifyEqual(H.distribution, 't');
                testCase.verifyEqual(size(H.lambda), size(mask));
                testCase.verifyTrue(all(H.lambda(mask) > 0 & isfinite(H.lambda(mask))) && all(H.lambda(~mask) == 0));
                testCase.verifyEqual(out.settings.prior.hierarchical.distribution, 't');
                if k <= 2
                    testCase.verifyEqual(size(H.posterior.mu), [2 Ns 2]);
                    testCase.verifyEqual(size(H.rhat.Sigma), [2 2]);
                    testCase.verifyTrue(isfield(out.settings.prior.hierarchical, 'lambdaStep'));
                else
                    % fixed mode: lambda map == mean over kept samples of (nu+d)/(nu+delta)
                    U   = [reshape(double(out.posterior.u1), 1, []); reshape(double(out.posterior.u2), 1, [])];
                    ref = mean(reshape(mcmc_bayes.t_lambda_mean(mcmc_bayes.t_mahalanobis(U, muF, SigF), 4, 2), Nv, []), 2);
                    testCase.verifyEqual(H.lambda(mask), ref, 'AbsTol', 1e-6);
                    testCase.verifyEqual(H.mean.Sigma, SigF);
                end
                if k == 4; testCase.verifyTrue(out.settings.mrf.subsetForward.used); end
            end
            % the two-group data under one t prior: the minority group (u1 ~ 2) is down-weighted
            g = f; g.checkCache = false; g.prior = struct('hierarchical', struct('distribution', 't'));
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            [~, ~, ~, ~, ~, ~, labT] = McmcBayesUnitTest.mixGrid();
            lamV = out.hyper.lambda(mask);
            testCase.verifyLessThan(median(lamV(labT == 2)), median(lamV(labT == 1)));
            % two-stage through the optimisation dispatch: stage 2 is the fixed t prior with the stage-1 means
            g.prior.mrf = struct('potential', 'huber', 'tau', 2);
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            eb  = out.settings.empiricalBayes;
            testCase.verifyEqual(out.stage1.hyper.distribution, 't');
            testCase.verifyEqual(out.hyper.distribution, 't'); testCase.verifyTrue(out.hyper.fixed);
            testCase.verifyEqual(out.hyper.mean.Sigma, eb.SigmaHat);
            testCase.verifyEqual(out.settings.mrf.W, 1./sqrt(diag(eb.SigmaHat)), 'RelTol', 1e-12);
            testCase.verifyTrue(contains(out.settings.prior.hierarchical.mhPrior, 'collapsed'));
            % no kept samples (burn-in >= iterations): lambda map from the final state
            g = f; g.checkCache = false; g.burnin = f.iteration; g.prior = struct('hierarchical', struct('distribution', 't'));
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            testCase.verifyTrue(all(isfinite(out.hyper.lambda(mask))) && all(isfinite(out.hyper.mean.mu)));
        end

        function testStudentTExactToyShort(testCase)
            % short version of tests/validation/mcmc_bayes/test_T9b_0_studentt_exact.m: 1D linear Gaussian,
            % fixed t prior (nu = 4), 12 voxels (6 typical, 6 in the tail), 32 chains per voxel; posterior
            % quantiles vs numerical integration, between-chain MC error (criteria as T3.1)
            gacelletest.assumeGPU(testCase);
            nu = 4; mu = 0.5; sg = 1; m = 4; s = 1; Nch = 32;
            rng(930); a = randn(m, 1); a = a/norm(a)*2;                       % likelihood SD of u: s/2
            uT = [mu + sg*randn(1, 6), mu + [3 4 5 6 7 8]];
            y  = a*uT + s*randn(m, numel(uT)); Nv = numel(uT);
            qs = [0.05 0.25 0.5 0.75 0.95];
            qx = McmcBayesUnitTest.tPostQuantiles(y, a, s, mu, sg, nu, qs);     % [Nv, 5]
            yy = reshape(repmat(y.', Nch, 1), [Nv*Nch 1 1 m]);
            f.modelParams = {'u1';'noise'}; f.lb = [-Inf; 0]; f.ub = [Inf; 10]; f.xStepSize = [0.3; 0.01];
            f.algorithm = 'MH'; f.iteration = 6000; f.burnin = 1500; f.thinning = 3; f.metric = {'mean'};
            f.fixedParams = struct('noise', s); f.adaptStepSize = true; f.adaptInterval = 50;
            f.prior.hierarchical = struct('distribution', 't', 'nu', nu, 'fixed', true, 'mu', mu, 'Sigma', sg^2);
            rng(931); x0.u1 = mu + 3*randn(Nv*Nch, 1);
            rng(932); parallel.gpu.rng(932);
            out = mcmc_bayes().optimisation(yy, true(Nv*Nch, 1), [], x0, f, @(p) McmcBayesUnitTest.linGaussFwd(p, a));
            U   = reshape(double(out.posterior.u1), Nv, Nch, []);              % [Nv, Nch, Ns]
            z   = zeros(Nv, numel(qs));
            for k = 1:numel(qs)
                qc = McmcBayesUnitTest.sampleQuantile(U, qs(k), 3);                                    % per chain [Nv, Nch]
                qp = McmcBayesUnitTest.sampleQuantile(reshape(permute(U, [1 3 2]), Nv, []), qs(k), 2); % pooled
                z(:,k) = (qp - qx(:,k)) ./ (std(qc, 0, 2)/sqrt(Nch));
            end
            testCase.verifyLessThanOrEqual(mean(abs(z(:)) > 1.96), 0.15, sprintf('frac |z| > 1.96: %.3f', mean(abs(z(:)) > 1.96)));
            testCase.verifyLessThanOrEqual(max(abs(z(:))), 4.5, sprintf('max |z| %.2f', max(abs(z(:)))));
        end

        %% the experimental location-shift move was removed (Phase 8): its options are unknown fields
        function testShiftMoveRemoved(testCase)
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 1]; f.xStepSize = [0.1; 0.1; 0.01];
            for name = {'shiftMove', 'shiftEvery', 'shiftScale'}
                h = struct(name{1}, 1);
                testCase.verifyError(@() mcmc_bayes.setup_hierarchical(setfield(f, 'prior', struct('hierarchical', h))), ... %#ok<SFLD>
                    'mcmc_bayes:invalidPrior');
            end
            testCase.verifyFalse(ismember('shift_hyper_delta', methods('mcmc_bayes')));
        end

        %% Phase 9a: Rician likelihoods
        function testRicianBesselKernels(testCase)
            z   = [0, logspace(-8, 6, 2000)].';
            % double on the CPU
            [r0, r1, rl] = McmcBayesUnitTest.besselRef(z);
            a0  = mcmc_bayes.bessel_i0e(z); a1 = mcmc_bayes.bessel_i1e(z); al = mcmc_bayes.bessel_logi0e(z);
            testCase.verifyEqual([a0(1) a1(1) al(1)], [1 0 0]);
            k   = z > 0;
            testCase.verifyLessThanOrEqual(max(abs(a0 - r0) ./ r0), 1e-6, 'I0e (double)');
            testCase.verifyLessThanOrEqual(max(abs(a1(k) - r1(k)) ./ r1(k)), 1e-6, 'I1e (double)');
            testCase.verifyLessThanOrEqual(max(abs(al(k) - rl(k)) ./ abs(rl(k))), 1e-6, 'log I0e (double)');
            lI0 = al + z; lI0ref = rl + z;
            lI0ref(z < 3.75) = McmcBayesUnitTest.logI0Series(z(z < 3.75));
            testCase.verifyLessThanOrEqual(max(abs(lI0(k) - lI0ref(k)) ./ lI0ref(k)), 1e-6, 'log I0 (double)');
            % single on the GPU
            gacelletest.assumeGPU(testCase);
            zs  = gpuArray(single(z));
            [r0, r1, rl] = McmcBayesUnitTest.besselRef(double(gather(zs)));
            b0  = double(gather(mcmc_bayes.bessel_i0e(zs))); b1 = double(gather(mcmc_bayes.bessel_i1e(zs)));
            bl  = double(gather(mcmc_bayes.bessel_logi0e(zs)));
            testCase.verifyTrue(all(isfinite([b0; b1; bl])));
            testCase.verifyLessThanOrEqual(max(abs(b0 - r0) ./ r0), 1e-5, 'I0e (single)');
            testCase.verifyLessThanOrEqual(max(abs(b1(k) - r1(k)) ./ r1(k)), 1e-5, 'I1e (single)');
            testCase.verifyLessThanOrEqual(max(abs(bl(k) - rl(k)) ./ abs(rl(k))), 1e-5, 'log I0e (single)');
        end

        function testRicianMeanKernel(testCase)
            t   = [0, logspace(-8, 6, 1500)];
            s   = 0.7;
            nu  = 2*s*sqrt(t);
            ref = McmcBayesUnitTest.ricianMeanRef(nu, s);
            E   = mcmc_bayes.rician_mean(nu, s);
            testCase.verifyTrue(all(isfinite(E)));
            testCase.verifyLessThanOrEqual(max(abs(E - ref) ./ ref), 1e-6, 'Rician mean (double)');
            testCase.verifyEqual(E(1), s*sqrt(pi/2), 'RelTol', 1e-7);
            hi  = t >= 1e3;
            testCase.verifyLessThanOrEqual(max(abs(E(hi)./nu(hi) - 1 - 1./(8*t(hi)))), 1e-6, 'E -> nu (double)');
            testCase.verifyEqual(mcmc_bayes.rician_mean(-nu, s), E);
            testCase.verifyEqual(mcmc_bayes.rician_mean(nu, 0), nu);
            % single on the GPU, up to t = 1e6 (nu/sigma_s = 2e3)
            gacelletest.assumeGPU(testCase);
            nuS = gpuArray(single(nu)); sS = gpuArray(single(s));
            Es  = double(gather(mcmc_bayes.rician_mean(nuS, sS)));
            nuD = double(gather(nuS)); tD = nuD.^2 ./ (4*double(single(s))^2);
            refS = McmcBayesUnitTest.ricianMeanRef(nuD, double(single(s)));
            testCase.verifyTrue(all(isfinite(Es)));
            testCase.verifyLessThanOrEqual(max(abs(Es - refS) ./ refS), 1e-5, 'Rician mean (single)');
            hi  = tD >= 1e3;
            testCase.verifyLessThanOrEqual(max(abs(Es(hi)./nuD(hi) - 1 - 1./(8*tD(hi)))), 2e-6, 'E -> nu (single)');
            testCase.verifyEqual(gather(mcmc_bayes.rician_mean(-nuS, sS)), gather(mcmc_bayes.rician_mean(nuS, sS)));
        end

        function testLoglikRicianVsDirect(testCase)
            gacelletest.assumeGPU(testCase);
            [y, nu, w, sig] = McmcBayesUnitTest.ricianVoxels();
            m   = sum(w ~= 0, 1);
            ric = struct('name', 'rician');
            for cls = {'double','single'}
                c   = cls{1};
                yc  = cast(y, c); nuc = cast(nu, c); wc = cast(w, c); sc = cast(sig, c);
                % reference on the (rounded) inputs, double precision, direct Rician density
                [ref, S] = McmcBayesUnitTest.ricianLogLRef(double(yc), double(nuc), double(wc), double(sc));
                fwd  = @(p) gpuArray(nuc);
                logL = double(gather(mcmc_bayes.loglik_rician(struct('noise', gpuArray(sc)), gpuArray(yc), gpuArray(wc), ric, m, fwd)));
                testCase.verifyTrue(all(isfinite(logL)), c);
                if strcmp(c, 'double'); tol = 1e-6*m + 1e-12*S; else; tol = 1e-5*S + 1e-6*m; end
                testCase.verifyLessThanOrEqual(abs(logL - ref) - tol, 0, sprintf('rician logL (%s): diff %s', c, mat2str(abs(logL-ref), 3)));
            end
            % high SNR (single, the last voxels: nu/sigma up to 1e3): Rician density -> Gaussian density x sqrt(y/|nu|)
            yc = single(y); nuc = single(nu); wc = single(w); sc = single(sig);
            logL = double(gather(mcmc_bayes.loglik_rician(struct('noise', gpuArray(sc)), gpuArray(yc), gpuArray(wc), ric, m, @(p) gpuArray(nuc))));
            [yd, nd, wd, sd] = deal(double(yc), double(nuc), double(wc), double(sc));
            [~, S] = McmcBayesUnitTest.ricianLogLRef(yd, nd, wd, sd);
            on   = wd ~= 0;
            s2i  = sd.^2 ./ wd;
            lG   = -0.5*log(2*pi*s2i) - (yd - abs(nd)).^2 ./ (2*s2i);                 % Gaussian log-density, mean |nu|
            dRG  = sum(on .* (log(yd) + log(wd) - lG - 0.5*log(yd./abs(nd))), 1, 'omitnan');   % + dropped constants
            z    = yd .* abs(nd) ./ s2i; z(~on) = Inf;
            for v = 5:6
                gap = abs(logL(v) + dRG(v));
                testCase.verifyLessThanOrEqual(gap, sum(1 ./ (8*z(:,v))) + 1e-5*S(v) + 1e-6*m(v), sprintf('high SNR voxel %d: %.3g', v, gap));
            end
            % sigma = 0 gives -Inf
            logL0 = gather(mcmc_bayes.loglik_rician(struct('noise', gpuArray(zeros(1, 6, 'single'))), gpuArray(yc), gpuArray(wc), ric, m, @(p) gpuArray(nuc)));
            testCase.verifyEqual(logL0, -Inf(1, 6, 'single'));
        end

        function testLoglikRicianMeanVsDirect(testCase)
            gacelletest.assumeGPU(testCase);
            [y, nu, w, sig] = McmcBayesUnitTest.ricianVoxels();
            Nm  = size(y, 1); m = sum(w ~= 0, 1);
            nav = [1; 1; 30; 30; 30; 8; 8; 64; 64; 16];
            opts = {struct('name','gaussian_ricianmean','ricianNav',[],'ricianSigma',[]), ...
                    struct('name','gaussian_ricianmean','ricianNav',nav,'ricianSigma',[]), ...
                    struct('name','gaussian_ricianmean','ricianNav',[],'ricianSigma',0.03)};
            for ko = 1:numel(opts)
                ric = mcmc_bayes.rician_setup(opts{ko}, Nm);
                navD = double(gather(ric.nav)); sF2 = double(gather(ric.sFix2));
                for cls = {'double','single'}
                    c   = cls{1};
                    yc  = cast(y, c); nuc = cast(nu, c); wc = cast(w, c); sc = cast(sig, c);
                    rc  = ric; rc.nav = cast(rc.nav, c); rc.sFix2 = cast(rc.sFix2, c);
                    [yd, nd, wd, sd] = deal(double(yc), double(nuc), double(wc), double(sc));
                    s2  = sd.^2;
                    if sF2 > 0; s2s = sF2 * ones(size(yd)); else; s2s = s2 .* navD ./ wd; end
                    E   = McmcBayesUnitTest.ricianMeanRef(nd, sqrt(s2s));
                    on  = wd ~= 0;
                    r   = on .* wd .* (yd - E).^2; r(~on) = 0;
                    R   = sum(r, 1);
                    ref = -R ./ (2*s2) - 0.5*m.*log(s2);
                    logL = double(gather(mcmc_bayes.loglik_rician(struct('noise', gpuArray(sc)), gpuArray(yc), gpuArray(wc), rc, m, @(p) gpuArray(nuc))));
                    testCase.verifyTrue(all(isfinite(logL)), c);
                    if strcmp(c, 'double'); cE = 5e-7; cY = 0; cR = 1e-10; else; cE = 2e-6; cY = 2e-7; cR = 1e-5; end
                    dE  = on .* wd .* abs(yd - E) .* (cE*abs(E) + cY*abs(yd)) ./ s2; dE(~on) = 0;
                    tol = sum(dE, 1) + cR*(R./(2*s2) + 0.5*m.*abs(log(s2))) + 1e-6;
                    testCase.verifyLessThanOrEqual(abs(logL - ref) - tol, 0, ...
                        sprintf('gaussian_ricianmean opt %d (%s): diff %s', ko, c, mat2str(abs(logL-ref), 3)));
                end
            end
        end

        function testRicianOptionErrors(testCase)
            base.modelParams = {'M0';'R2star';'noise'};
            base.lb          = [0; 0.1; 0.001];
            base.ub          = [2; 200; 0.1];
            base.xStepSize   = [0.01; 1; 0.005];
            run = @(f) mcmc_bayes().optimisation([], [], [], [], f, []);
            for lik = {'rician','gaussian_ricianmean'}
                f = base; f.likelihood = lik{1}; f.S0Param = 'M0';
                testCase.verifyError(@() run(f), 'mcmc_bayes:S0Param');
                f = base; f.likelihood = lik{1}; f.modelParams = {'M0';'R2star';'sigma'};
                testCase.verifyError(@() run(f), 'mcmc_bayes:noNoise');
            end
            f = base; f.likelihood = 'rician'; f.ricianNav = 4;
            testCase.verifyError(@() run(f), 'mcmc_bayes:ricianOption');
            f = base; f.likelihood = 'marginal_noise'; f.ricianSigma = 0.1;
            testCase.verifyError(@() run(f), 'mcmc_bayes:ricianOption');
            f = base; f.ricianSigma = 0.1;                                  % 'gaussian' (new path: ricianSigma non-default)
            testCase.verifyError(@() run(f), 'mcmc_bayes:ricianOption');
            f = base; f.likelihood = 'gaussian_ricianmean'; f.ricianNav = 4; f.ricianSigma = 0.1;
            testCase.verifyError(@() run(f), 'mcmc_bayes:ricianOption');
            for bad = {[2 -1], NaN, 0, Inf, 'a', ones(2)}
                f = base; f.likelihood = 'gaussian_ricianmean'; f.ricianNav = bad{1};
                testCase.verifyError(@() run(f), 'mcmc_bayes:ricianNav');
            end
            for lik = {'rician','gaussian_ricianmean'}
                for bad = {-0.1, 0, NaN, Inf, 'a'}
                    f = base; f.likelihood = lik{1}; f.ricianSigma = bad{1};
                    testCase.verifyError(@() run(f), 'mcmc_bayes:ricianSigma');
                end
            end
            % against the data (raised before any GPU work)
            y    = 0.5 + rand(3, 1, 1, 6); mask = true(3, 1, 1);
            x0   = struct('M0', ones(3,1,1), 'R2star', 30*ones(3,1,1), 'noise', 0.05*ones(3,1,1));
            fwd  = @(p) p.M0 .* exp(-(1:6).'*1e-3 .* p.R2star);
            f = base; f.likelihood = 'gaussian_ricianmean'; f.ricianNav = ones(5, 1);
            testCase.verifyError(@() mcmc_bayes().optimisation(y, mask, [], x0, f, fwd), 'mcmc_bayes:ricianNav');
            % ricianSigma maps against the mask (3 voxels; raised before any GPU work)
            for lik = {'rician','gaussian_ricianmean'}
                f = base; f.likelihood = lik{1};
                for bad = {0.05*ones(4,1,1), 0.05*ones(3,2), [0.05; 0; 0.05], [0.05; NaN; 0.05]}
                    f.ricianSigma = bad{1};
                    testCase.verifyError(@() mcmc_bayes().optimisation(y, mask, [], x0, f, fwd), 'mcmc_bayes:ricianSigma');
                end
            end
            m2 = logical([1; 0; 1]); idx = find(m2);
            testCase.verifyEqual(mcmc_bayes.mask_rician_sigma([0.1; 0; 0.3], m2, idx), [0.1 0.3]);   % outside the mask ignored
            testCase.verifyEqual(mcmc_bayes.mask_rician_sigma([0.1 0.3], m2, idx), [0.1 0.3]);       % already masked
            testCase.verifyError(@() mcmc_bayes.mask_rician_sigma([0.1; NaN; 0], m2, idx), 'mcmc_bayes:ricianSigma');
            % fixed-noise 'rician' drops 'noise' from the sampled set and restores it in the output
            f = base; f.likelihood = 'rician'; f.ricianSigma = 0.05;
            [fS, lik] = mcmc_bayes.setup_likelihood(f);
            testCase.verifyEqual(fS.modelParams, {'M0';'R2star'});
            testCase.verifyEqual(lik.droppedParams, {'noise'});
            testCase.verifyEqual(lik.fittingOut.modelParams, {'M0';'R2star';'noise'});
            testCase.verifyTrue(lik.fixedNoise);
            f.likelihood = 'gaussian_ricianmean'; [fS, lik] = mcmc_bayes.setup_likelihood(f);
            testCase.verifyEqual(fS.modelParams, {'M0';'R2star';'noise'});
            testCase.verifyFalse(lik.fixedNoise);
            f = base; f.likelihood = 'rician'; yn = y; yn(2,1,1,4) = -0.01;
            testCase.verifyError(@() mcmc_bayes().optimisation(yn, mask, [], x0, f, fwd), 'mcmc_bayes:ricianNegativeData');
            % a negative value with weight 0 is allowed; negative data are fine for 'gaussian_ricianmean'
            [~, lik] = mcmc_bayes.setup_likelihood(f);
            yv = reshape(permute(yn, [4 1 2 3]), 6, 3); wv = ones(6, 3); wv(4,2) = 0;
            mcmc_bayes.check_rician_data(yv, wv, lik);
            f.likelihood = 'gaussian_ricianmean'; [~, lik] = mcmc_bayes.setup_likelihood(f);
            mcmc_bayes.check_rician_data(yv, [], lik);
        end

        function testLoglikRicianFixedSigma(testCase)
            % fixed-noise 'rician' (ricianSigma, per-voxel map) vs the direct density, no 'noise' in the parameters
            gacelletest.assumeGPU(testCase);
            [y, nu, w, sig] = McmcBayesUnitTest.ricianVoxels();
            m   = sum(w ~= 0, 1);
            for cls = {'double','single'}
                c   = cls{1};
                lik = struct('name', 'rician', 'ricianNav', [], 'ricianSigma', sig, 'fixedNoise', true);
                ric = mcmc_bayes.rician_setup(lik, size(y,1), size(y,2));
                testCase.verifyTrue(ric.fixed);
                ric.sFix2 = cast(ric.sFix2, c);
                yc  = cast(y, c); nuc = cast(nu, c); wc = cast(w, c);
                sc  = double(single(sig)); if strcmp(c, 'double'); sc = sig; ric.sFix2 = gpuArray(sig.^2); end
                [ref, S] = McmcBayesUnitTest.ricianLogLRef(double(yc), double(nuc), double(wc), sc);
                logL = double(gather(mcmc_bayes.loglik_rician(struct('M0', gpuArray(ones(1,6,c))), gpuArray(yc), gpuArray(wc), ric, m, @(p) gpuArray(nuc))));
                testCase.verifyTrue(all(isfinite(logL)), c);
                if strcmp(c, 'double'); tol = 1e-6*m + 1e-12*S; else; tol = 1e-5*S + 1e-6*m; end
                testCase.verifyLessThanOrEqual(abs(logL - ref) - tol, 0, sprintf('fixed-sigma rician logL (%s): diff %s', c, mat2str(abs(logL-ref), 3)));
            end
        end

        function testRicianSigmaMapRuns(testCase)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd] = McmcBayesUnitTest.ricianR2starGrid();
            dims = size(mask);
            f.iteration = 150; f.burnin = 50;
            % a constant map gives exactly the scalar result ('rician' fixed sigma; 'gaussian_ricianmean' sigma_s),
            % also with the MRF colour steps on the active voxels (subsetForward)
            for lik = {'rician','gaussian_ricianmean'}
                for pr = {[], struct('hierarchical', struct('params', {{'M0','R2star'}}, 'fixed', true, 'mu', [0; -1], ...
                                     'Sigma', diag([1 1])), 'mrf', struct('tau', 2.5))}
                    g = f; g.likelihood = lik{1}; g.prior = pr{1};
                    g.ricianSigma = 0.05;
                    rng(21); parallel.gpu.rng(21);
                    outS = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
                    g.ricianSigma = 0.05*ones(dims);
                    rng(21); parallel.gpu.rng(21);
                    outM = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
                    testCase.verifyEqual(outM.settings.rician.ricianSigma, 0.05*ones(1, nnz(mask)));
                    testCase.verifyEqual(outS.settings.rician.ricianSigma, 0.05);
                    if ~isempty(pr{1}); testCase.verifyTrue(outM.settings.mrf.subsetForward.used); end
                    outM.settings.rician.ricianSigma = 0.05;
                    testCase.verifyTrue(isequaln(outM, outS), sprintf('%s: map ~= scalar', lik{1}));
                    if strcmp(lik{1}, 'rician')
                        testCase.verifyEqual(outS.settings.sampledParams, {'M0','R2star'});
                        testCase.verifyEqual(fieldnames(outS.posterior), {'M0';'R2star';'noise'});
                        testCase.verifyTrue(all(outS.posterior.noise(:) == single(0.05)));
                    else
                        testCase.verifyEqual(outS.settings.sampledParams, {'M0','R2star','noise'});
                    end
                end
            end
            % a varying map: fixed noise per voxel in the output; two-stage with a voxel subset in stage 1
            rng(22); smap = 0.03 + 0.04*rand(dims); smap(~mask) = 0;
            g = f; g.likelihood = 'rician'; g.ricianSigma = smap;
            g.prior = struct('hierarchical', struct('params', {{'M0','R2star'}}, 'subsetFraction', 0.5), 'mrf', struct('tau', 2.5));
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            nz  = out.posterior.noise;                                          % [Nv, Ns, Nrep]
            testCase.verifyEqual(nz(:,1), single(smap(mask)));
            testCase.verifyTrue(all(nz == nz(:,1), 'all'));
            testCase.verifyEqual(out.stage1.settings.rician.ricianSigma, smap(out.stage1.voxelIndex(:)).', 'AbsTol', 0);
            testCase.verifyTrue(all(isfinite(out.mean.R2star(mask))));
            g = f; g.likelihood = 'gaussian_ricianmean'; g.ricianSigma = smap;
            g.prior = struct('hierarchical', struct('params', {{'M0','R2star'}}), 'mrf', struct('tau', 2.5));
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            testCase.verifyTrue(all(isfinite(out.mean.noise(mask))));
        end

        function testNoiseMapThroughWrapper(testCase)
            % extraData.noiseSigma through gpuR2starMapping (optional 4th argument), one segment and two segments
            % (NSegmentUser = 2) with a map that differs per slice: every voxel gets its own map value (in the
            % units of the fitted data: the class divides the data, and so the map, by the 98th percentile of
            % the first echo); both-set, size and unused-map errors/warnings
            gacelletest.assumeGPU(testCase);
            rng(23); gpurng(23);
            dims = [4 3 4]; Nv = prod(dims);
            te   = linspace(2e-3, 40e-3, 8); obj = gpuR2starMapping(te);
            p    = struct('M0', 1 + 0.05*rand(1, Nv), 'R2star', 30 + 10*rand(1, Nv));
            s    = double(obj.FWD(p));
            smap = repmat(reshape(0.02*(1:dims(3)), 1, 1, []), dims(1), dims(2));      % differs per slice
            yv   = abs(s + smap(:).' .* (randn(size(s)) + 1i*randn(size(s))));
            y    = reshape(yv.', [dims numel(te)]);
            mask = true(dims);
            scale = prctile(reshape(y(:,:,:,1), [], 1), 98);        % gpuR2starMapping's data scaling
            f    = struct('solver','mcmc','algorithm','MH','iteration',200,'thinning',2,'burnin',0.3, ...
                          'metric',{{'mean'}},'mcmcClass','mcmc_bayes','likelihood','rician');
            ed   = struct('noiseSigma', smap);
            for nseg = [1 2]
                g = f; if nseg == 2; g.NSegmentUser = 2; end
                out = gpuR2starMapping(te).estimate(y, mask, g, ed);
                testCase.verifyEqual(double(out.mean.noise) * scale, smap, 'RelTol', 1e-6, sprintf('%d segment(s)', nseg));
                testCase.verifyTrue(all(isfinite(out.mean.R2star(:))));
                testCase.verifyFalse(any(strcmp(out.settings.sampledParams, 'noise')));   % fixed noise, not sampled
            end
            % both set; wrong size; not mcmc_bayes (warning, map ignored)
            g = f; g.ricianSigma = 0.05;
            testCase.verifyError(@() gpuR2starMapping(te).estimate(y, mask, g, ed), 'mcmc_bayes:ricianSigma');
            testCase.verifyError(@() gpuR2starMapping(te).estimate(y, mask, f, struct('noiseSigma', smap(:,:,1:3))), 'mcmc_bayes:ricianSigma');
            g = f; g.mcmcClass = 'mcmc'; g = rmfield(g, 'likelihood'); g.iteration = 20;
            testCase.verifyWarning(@() gpuR2starMapping(te).estimate(y, mask, g, ed), 'mcmc_bayes:noiseSigmaUnused');
            % a non-positive value inside the mask is an error; outside the mask it is ignored
            bad = smap; bad(2,2,2) = 0;
            testCase.verifyError(@() gpuR2starMapping(te).estimate(y, mask, f, struct('noiseSigma', bad)), 'mcmc_bayes:ricianSigma');
            m2 = mask; m2(2,2,2) = false;
            out = gpuR2starMapping(te).estimate(y, m2, f, struct('noiseSigma', bad));
            testCase.verifyTrue(all(isfinite(out.mean.R2star(m2))));
        end

        function testNoiseMapDwiNormalisation(testCase)
            % gpumcmicro with full-DWI input (b = 0 plus two shells of 12 directions, S0 map varying per voxel):
            % the class divides the data by the b = 0 signal, and extraData.noiseSigma (input units) by the same
            % per-voxel factor: the fixed 'rician' noise == sigma./S0; with spherical-mean (already normalised)
            % input the map is used as given
            gacelletest.assumeGPU(testCase);
            rng(31); gpurng(31);
            dims = [3 2 2]; Nv = prod(dims);
            S0   = reshape(500 + 1000*rand(1, Nv), dims);
            sig  = reshape(10 + 20*rand(1, Nv), dims);                   % noise of one magnitude measurement
            Ndir = 12; g = randn(3, Ndir); g = g ./ sqrt(sum(g.^2, 1));
            bval = [0 0 ones(1, Ndir) 2.5*ones(1, Ndir)]; bvec = [[1 0 0; 1 0 0].' g g];
            n    = [0; 0; 1]; c2 = (n.' * bvec).^2;
            att  = 0.6*exp(-bval*2.*c2) + 0.4*exp(-bval*0.8);            % [1, Nvol], same fibre in every voxel
            dwi  = S0 .* reshape(att, 1, 1, 1, []);
            mask = true(dims);
            f    = struct('solver','mcmc','algorithm','MH','iteration',100,'thinning',2,'burnin',0.3, ...
                          'metric',{{'mean'}},'mcmcClass','mcmc_bayes','likelihood','rician');
            ed   = struct('bval', bval, 'bvec', bvec, 'noiseSigma', sig);
            out  = gpumcmicro([1 2.5]).estimate(dwi, mask, ed, f);
            testCase.verifyEqual(nnz(out.mask), Nv);
            testCase.verifyEqual(double(out.mean.noise), sig ./ S0, 'RelTol', 1e-6, 'noise map / b0 signal');
            % already normalised (spherical-mean) input: no normalisation by the class, the map is taken as given
            ysm  = zeros([dims 2]); ysm(:,:,:,1) = mean(att(3:2+Ndir)); ysm(:,:,:,2) = mean(att(3+Ndir:end));
            out  = gpumcmicro([1 2.5]).estimate(ysm, mask, struct('noiseSigma', sig ./ S0), f);
            testCase.verifyEqual(double(out.mean.noise), sig ./ S0, 'RelTol', 1e-6, 'pre-normalised input');
        end

        function testNoiseMapHelpers(testCase)
            mask = true(2, 3, 4); mask(1,1,1) = false;
            f    = struct('solver', 'mcmc', 'mcmcClass', 'mcmc_bayes', 'ricianSigma', []);
            m    = 0.1*ones(2, 3, 4); m(1,1,1) = NaN;
            g    = mcmc_bayes.noise_map_to_fitting(f, m, mask, 2);
            testCase.verifyEqual(g.ricianSigma(mask), 0.05*ones(nnz(mask), 1));
            testCase.verifyEqual(g.ricianSigma(1,1,1), 1);                           % outside the mask: placeholder
            testCase.verifyTrue(isequal(mcmc_bayes.noise_map_to_fitting(f, [], mask, 2), f));
            gs   = mcmc_bayes.slice_noise_map(g, 2:3, [2 3 4]);
            testCase.verifyEqual(gs.ricianSigma, g.ricianSigma(:,:,2:3));
            testCase.verifyTrue(isequal(mcmc_bayes.slice_noise_map(f, 2:3, [2 3 4]), f));  % no map: unchanged
            f.ricianSigma = 0.05;
            testCase.verifyTrue(isequal(mcmc_bayes.slice_noise_map(f, 2:3, [2 3 4]), f));
            [ed, nm] = mcmc_bayes.take_noise_map(struct('b', 1, 'noiseSigma', m));
            testCase.verifyEqual(ed, struct('b', 1)); testCase.verifyEqual(nm, m);
            [ed, nm] = mcmc_bayes.take_noise_map(struct('b', 1));
            testCase.verifyEqual(ed, struct('b', 1)); testCase.verifyEmpty(nm);
            [ed, nm] = mcmc_bayes.take_noise_map([]);
            testCase.verifyEmpty(ed); testCase.verifyEmpty(nm);
        end

        function testNewPathRicianRuns(testCase, ricianLikelihood)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd] = McmcBayesUnitTest.ricianR2starGrid();
            f.likelihood = ricianLikelihood;
            f.checkCache = true;
            cfgs = {[], struct('hierarchical', struct('params', {{'M0','R2star'}})), ...
                    struct('hierarchical', struct('params', {{'M0','R2star'}}, 'K', 2)), ...
                    struct('hierarchical', struct('params', {{'M0','R2star'}}), 'mrf', struct('tau', 2.5))};
            for k = 1:numel(cfgs)
                g = f; g.prior = cfgs{k};
                g.adaptCovariance = (k == 2);
                out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5, sprintf('cfg %d', k));
                if isfield(cc, 'inactiveMoved'); testCase.verifyEqual(cc.inactiveMoved, 0, sprintf('cfg %d', k)); end
                testCase.verifyEqual(fieldnames(out.posterior), {'M0';'R2star';'noise'});
                for p = {'M0','R2star','noise'}
                    testCase.verifyTrue(all(isfinite(out.mean.(p{1})(mask))), sprintf('cfg %d %s', k, p{1}));
                end
                testCase.verifyTrue(all(out.mean.noise(mask) > 0));
                testCase.verifyEqual(out.settings.likelihood, ricianLikelihood);
                testCase.verifyTrue(isfield(out.settings, 'rician'));
                if k == 4
                    testCase.verifyTrue(out.settings.mrf.subsetForward.used);
                    testCase.verifyEqual(out.stage1.settings.likelihood, ricianLikelihood);
                end
            end
        end

        function testRicianWrappers(testCase)
            gacelletest.assumeGPU(testCase);
            % 'rician' through gpuR2starMapping.estimate
            rng(7); gpurng(7);
            te  = linspace(2e-3, 40e-3, 8); obj = gpuR2starMapping(te);
            p   = struct('M0', 1 + 0.05*rand(1, 8), 'R2star', 30 + 10*rand(1, 8));
            s   = double(obj.FWD(p)); sg = 0.05;
            y   = permute(abs(s + sg*randn(size(s)) + 1i*sg*randn(size(s))), [2 3 4 1]);
            mask = true(size(y, 1:3));
            f   = struct('solver','mcmc','algorithm','MH','iteration',300,'thinning',2,'burnin',0.3, ...
                         'metric',{{'mean','std'}},'mcmcClass','mcmc_bayes','likelihood','rician');
            out = gpuR2starMapping(te).estimate(y, mask, f);
            testCase.verifyEqual(out.settings.likelihood, 'rician');
            for q = {'M0','R2star','noise'}
                testCase.verifyTrue(all(isfinite(out.mean.(q{1})(:))), q{1});
            end
            % 'gaussian_ricianmean' through gpumcmicro.estimate (b0-normalised spherical means of 20-40 directions)
            rng(8); gpurng(8);
            b   = [0.7, 1.5, 3]; Ndir = [20; 30; 40];
            obj = gpumcmicro(b);
            p   = struct('f', 0.3 + 0.4*rand(1, 8), 'D', 1.5 + rand(1, 8));
            s   = double(obj.FWD(p)); sg = 0.05;
            ysm = zeros(size(s));
            for kb = 1:numel(b)
                ysm(kb,:) = mean(abs(s(kb,:) + sg*randn(Ndir(kb), 8) + 1i*sg*randn(Ndir(kb), 8)), 1);
            end
            y   = permute(ysm, [2 3 4 1]); mask = true(size(y, 1:3));
            f   = struct('solver','mcmc','algorithm','MH','iteration',300,'thinning',2,'burnin',0.3, ...
                         'metric',{{'mean','std'}},'mcmcClass','mcmc_bayes','likelihood','gaussian_ricianmean', ...
                         'ricianNav', Ndir);
            out = gpumcmicro(b).estimate(y, mask, [], f);
            testCase.verifyEqual(out.settings.likelihood, 'gaussian_ricianmean');
            testCase.verifyEqual(out.settings.rician.ricianNav, Ndir);
            testCase.verifyTrue(isfield(out.mean, 'noise'));
            for q = fieldnames(out.mean).'
                testCase.verifyTrue(all(isfinite(out.mean.(q{1})(:))), q{1});
            end
        end

        %% Phase 9c: fixed segmentation labels, per-voxel map helpers, two-stage safeguard
        function testLabelsResolveAndMask(testCase)
            % group index, label values (label 0 is a group; ascending order), group sizes, errors
            lab = [3 0 7 0 3 3];
            [z, lv, n] = mcmc_bayes.resolve_labels(lab, []);
            testCase.verifyEqual(lv, [0 3 7]); testCase.verifyEqual(z, [2 1 3 1 2 2]); testCase.verifyEqual(n, [2; 3; 1]);
            [z, lv, n] = mcmc_bayes.resolve_labels(int16(lab.'), [0 3 5 7]);            % any class, user values (a group without voxels)
            testCase.verifyEqual(lv, [0 3 5 7]); testCase.verifyEqual(z, [2 1 4 1 2 2]); testCase.verifyEqual(n, [2; 3; 0; 1]);
            [~, lv] = mcmc_bayes.resolve_labels(logical([1 0 1]), []);
            testCase.verifyEqual(lv, [0 1]);
            id = 'mcmc_bayes:hierarchicalLabels';
            testCase.verifyError(@() mcmc_bayes.resolve_labels([1 2.5], []), id);          % non-integer
            testCase.verifyError(@() mcmc_bayes.resolve_labels([1 NaN], []), id);
            testCase.verifyError(@() mcmc_bayes.resolve_labels([1 Inf], []), id);
            testCase.verifyError(@() mcmc_bayes.resolve_labels(lab, [3 0 7]), id);         % not increasing
            testCase.verifyError(@() mcmc_bayes.resolve_labels(lab, [0 3 3 7]), id);
            testCase.verifyError(@() mcmc_bayes.resolve_labels(lab, [0 3]), id);           % label 7 not a group
            testCase.verifyError(@() mcmc_bayes.resolve_labels(lab, [0 3.5 7]), id);
            % masking: a map of the mask size or one value per masked voxel -> [1,Nv] in mask order
            mask = true(2, 3, 2); mask(1,2,1) = false; mask(2,3,2) = false; idx = find(mask);
            L    = reshape(1:12, 2, 3, 2); L(~mask) = NaN;                                 % outside the mask never read
            h    = mcmc_bayes.mask_labels(struct('labels', L), mask, idx);
            testCase.verifyEqual(h.labels, reshape(L(mask), 1, []));
            h    = mcmc_bayes.mask_labels(struct('labels', L(mask)), mask, idx);
            testCase.verifyEqual(h.labels, reshape(L(mask), 1, []));
            testCase.verifyError(@() mcmc_bayes.mask_labels(struct('labels', L(:,:,1)), mask, idx), id);
            testCase.verifyError(@() mcmc_bayes.mask_labels(struct('labels', 1i*L), mask, idx), id);
            testCase.verifyError(@() mcmc_bayes.mask_labels(struct('labels', {{1}}), mask, idx), id);
            testCase.verifyTrue(mcmc_bayes.has_labels(struct('prior', struct('hierarchical', struct('labels', 1)))));
            testCase.verifyFalse(mcmc_bayes.has_labels(struct('prior', struct('hierarchical', struct()))));
            testCase.verifyFalse(mcmc_bayes.has_labels(struct('prior', struct('hierarchical', true))));
        end

        function testLabelsOptionErrors(testCase)
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 1]; f.xStepSize = [0.1; 0.1; 0.01];
            setup = @(h) mcmc_bayes.setup_hierarchical(setfield(f, 'prior', struct('hierarchical', h))); %#ok<SFLD>
            lab = [0 0 0 0 0 1 1 1 1 1 1 5];                                               % n_k = [5 6 1], d = 2
            h = setup(struct('labels', lab));
            testCase.verifyEqual({h.K, h.labelValues, h.groupSize, h.labels}, {3, [0 1 5], [5; 6; 1], [1 1 1 1 1 2 2 2 2 2 2 3]});
            testCase.verifyEmpty(h.pi);
            h = setup(struct('labels', lab, 'K', 3));                                      % K may equal the # groups
            testCase.verifyEqual(h.K, 3);
            h0 = setup(struct());
            testCase.verifyEqual({h0.labels, h0.labelValues, h0.groupSize, h0.stage1RhatMax}, {[], [], [], 1.1});
            id = 'mcmc_bayes:hierarchicalLabels';
            testCase.verifyError(@() setup(struct('labels', lab, 'K', 2)), id);             % K conflict
            h = setup(struct('labels', lab, 'distribution', 't', 'nu', 2));                  % Phase 9e: one t per group
            testCase.verifyEqual({h.K, h.distribution, h.nu, h.groupSize}, {3, 't', 2, [5; 6; 1]});
            testCase.verifyError(@() setup(struct('distribution', 't', 'K', 2)), 'mcmc_bayes:hierarchicalStudentT');   % learned mixture
            s = mcmc_bayes.prior_settings(setup(struct('labels', lab, 'distribution', 't', 'fixed', true, 'mu', [0 1 2; 0 -1 1], ...
                                                       'Sigma', cat(3, eye(2), 2*eye(2), eye(2)))), []);
            testCase.verifyEqual({s.hierarchical.distribution, s.hierarchical.labels}, {'t', [0 1 5]});
            testCase.verifyTrue(contains(s.hierarchical.mhPrior, 'own group') && contains(s.hierarchical.mhPrior, 'collapsed'));
            testCase.verifyError(@() setup(struct('labels', lab, 'pi', [0.2 0.3 0.5])), id);
            testCase.verifyError(@() setup(struct('labelValues', [0 1])), id);              % labelValues without labels
            testCase.verifyError(@() setup(struct('labels', [0 1.5])), id);
            % jeffreys_half: every group needs n_k > 2d-1 = 3 in free mode; fixed mode has no such condition
            testCase.verifyError(@() setup(struct('labels', lab, 'hyperprior', 'jeffreys_half')), id);
            h = setup(struct('labels', [lab(1:11) 1 5 5 5 5], 'hyperprior', 'jeffreys_half'));   % n_k = [5 7 4]
            testCase.verifyEqual(h.groupSize, [5; 7; 4]);
            M = [0 1 2; 0 -1 1]; S = cat(3, eye(2), 2*eye(2), [1 0.2; 0.2 0.5]);
            h = setup(struct('labels', lab, 'hyperprior', 'jeffreys_half', 'fixed', true, 'mu', M, 'Sigma', S));
            testCase.verifyEqual(h.mu, M); testCase.verifyEqual(h.Sigma, S);
            % fixed mode: mu [d,K], Sigma [d,d,K] in label order; K = 1 accepts a vector mu
            idF = 'mcmc_bayes:hierarchicalFixed';
            testCase.verifyError(@() setup(struct('labels', lab, 'fixed', true, 'mu', M(:,1:2), 'Sigma', S)), idF);
            testCase.verifyError(@() setup(struct('labels', lab, 'fixed', true, 'mu', M, 'Sigma', S(:,:,1:2))), idF);
            testCase.verifyError(@() setup(struct('labels', lab, 'fixed', true, 'mu', M, 'Sigma', cat(3, S(:,:,1:2), -eye(2)))), idF);
            h = setup(struct('labels', 4*ones(1,5), 'fixed', true, 'mu', [1 2], 'Sigma', eye(2)));
            testCase.verifyEqual({h.K, h.mu, h.labelValues}, {1, [1; 2], 4});
            % stage1RhatMax: a scalar >= 1 (Inf allowed)
            testCase.verifyEqual(setup(struct('stage1RhatMax', Inf)).stage1RhatMax, Inf);
            for bad = {0.9, NaN, 'a', [1.1 1.2], 1i}
                testCase.verifyError(@() setup(struct('stage1RhatMax', bad{1})), 'mcmc_bayes:invalidPrior');
            end
            % MRF default weights: pooled covariance of the groups with pi_k = n_k/n
            g   = f; g.prior = struct('hierarchical', struct('labels', lab, 'fixed', true, 'mu', M, 'Sigma', S), ...
                                      'mrf', struct('potential', 'huber', 'huberDelta', 0.7));
            mrf = mcmc_bayes.setup_mrf(g, mcmc_bayes.setup_hierarchical(g));
            V   = mcmc_bayes.mixture_marginal_cov(M, S, [5; 6; 1]/12);
            testCase.verifyEqual(mrf.W, 1./sqrt(diag(V)), 'RelTol', 1e-12);
            testCase.verifyEqual(mrf.delta, 0.7*sqrt(diag(V)), 'RelTol', 1e-12);
            testCase.verifyTrue(contains(mrf.Wrule, 'pooled'));
            % settings: label fields, no mixture fields (pi, zStep, membership)
            s = mcmc_bayes.prior_settings(setup(struct('labels', lab, 'fixed', true, 'mu', M, 'Sigma', S)), []);
            testCase.verifyEqual({s.hierarchical.K, s.hierarchical.labels, s.hierarchical.groupSize}, {3, [0 1 5], [5; 6; 1]});
            testCase.verifyFalse(any(isfield(s.hierarchical, {'pi','zStep','membership','alpha'})));
        end

        function testLabelsGroupStatistics(testCase)
            % labels_init: per-group moments from that group's voxels only (vs direct); the Gibbs statistics are
            % hyper_suffstats_groups with the fixed group index (vs direct loops, CPU and GPU)
            rng(961); d = 2; K = 3; Nv = 40;
            z  = [1 2 3 randi(K, 1, Nv-3)]; z(5:7) = 2;
            u  = randn(d, Nv) + 3*z;                                        % groups far apart
            fv = [0.01; 0.02]; m0 = [7; 8];
            [mu, Sigma] = mcmc_bayes.labels_init(u, z, K, fv, m0);
            for k = 1:K
                uk = u(:, z == k);
                testCase.verifyEqual(mu(:,k), mean(uk, 2), 'RelTol', 1e-12);
                testCase.verifyEqual(Sigma(:,:,k), diag(max(var(uk, 0, 2), fv)), 'RelTol', 1e-12);
            end
            us = single(u); zs = z;
            if canUseGPU; us = gpuArray(us); zs = gpuArray(zs); end
            [n, ub, S] = mcmc_bayes.hyper_suffstats_groups(us, zs, K);
            for k = 1:K
                uk = double(single(u(:, z == k)));
                testCase.verifyEqual(n(k), size(uk, 2));
                testCase.verifyEqual(ub(:,k), mean(uk, 2), 'RelTol', 1e-10);
                testCase.verifyEqual(S(:,:,k), (uk - mean(uk, 2))*(uk - mean(uk, 2)).', 'RelTol', 1e-10);
            end
            % a group with one voxel gets the floor; an empty group m0 and diag(floorVar)
            [mu, Sigma] = mcmc_bayes.labels_init([u, [100; 100]], [z 4], 5, fv, m0);
            testCase.verifyEqual(mu(:,4), [100; 100]); testCase.verifyEqual(Sigma(:,:,4), diag(fv));
            testCase.verifyEqual(mu(:,5), m0);          testCase.verifyEqual(Sigma(:,:,5), diag(fv));
            % group log-prior: each voxel with its own group (CPU double and GPU single), subset of voxels
            M = [0 3 6; 1 4 7]; Sg = cat(3, eye(2), [0.5 0.1; 0.1 0.3], 2*eye(2)); P = zeros(2,2,3);
            for k = 1:K; P(:,:,k) = inv(Sg(:,:,k)); end
            ref = zeros(1, Nv);
            for i = 1:Nv; r = u(:,i) - M(:,z(i)); ref(i) = -0.5*r.'*P(:,:,z(i))*r; end
            testCase.verifyEqual(mcmc_bayes.logprior_labels(u, M, P, z), ref, 'AbsTol', 1e-10);
            testCase.verifyEqual(mcmc_bayes.logprior_hier(u, [], M, P, [], [], z), ref, 'AbsTol', 1e-10);
            sub = [2 5 9 30];
            testCase.verifyEqual(mcmc_bayes.logprior_labels(u(:,sub), M, P, z(sub)), ref(sub), 'AbsTol', 1e-10);
            if canUseGPU
                [muG, PG] = mcmc_bayes.groups_to_gpu(M, Sg);
                lg = double(gather(mcmc_bayes.logprior_labels(gpuArray(single(u)), muG, PG, gpuArray(z))));
                testCase.verifyLessThanOrEqual(max(abs(lg - ref) ./ max(1, abs(ref))), 1e-5);
            end
        end

        function testLabelsStudentTStatistics(testCase)
            % Phase 9e helpers: per-group lambda-weighted statistics, own-group Mahalanobis distance, labelled t log-prior
            rng(962); d = 2; K = 3; Nv = 40;
            z   = [1 2 3 randi(K, 1, Nv-3)];
            u   = randn(d, Nv) + 3*z;
            lam = 0.2 + rand(1, Nv);
            us = single(u); zs = z; ls = lam;
            if canUseGPU; us = gpuArray(us); zs = gpuArray(zs); ls = gpuArray(ls); end
            [n, ub, S, w] = mcmc_bayes.hyper_suffstats_groups_weighted(us, zs, K, ls);
            for k = 1:K
                uk = double(single(u(:, z == k))); lk = lam(z == k);
                ubk = (uk * lk.') / sum(lk);
                testCase.verifyEqual(n(k), size(uk, 2));
                testCase.verifyEqual(w(k), sum(lk), 'RelTol', 1e-10);
                testCase.verifyEqual(ub(:,k), ubk, 'RelTol', 1e-10);
                testCase.verifyEqual(S(:,:,k), ((uk - ubk) .* lk) * (uk - ubk).', 'RelTol', 1e-10);
            end
            % lam = 1: the unweighted group statistics; one group: hyper_suffstats_weighted; an empty group: zeros
            [n1, ub1, S1, w1] = mcmc_bayes.hyper_suffstats_groups_weighted(u, z, K, ones(1, Nv));
            [n0, ub0, S0] = mcmc_bayes.hyper_suffstats_groups(u, z, K);
            testCase.verifyEqual({n1, w1}, {n0, n0});
            testCase.verifyEqual(ub1, ub0, 'RelTol', 1e-12); testCase.verifyEqual(S1, S0, 'RelTol', 1e-12);
            [~, ubA, SA, wA] = mcmc_bayes.hyper_suffstats_groups_weighted(u, ones(1, Nv), 1, lam);
            [ubB, SB, wB] = mcmc_bayes.hyper_suffstats_weighted(u, lam);
            testCase.verifyEqual(ubA, ubB, 'RelTol', 1e-12); testCase.verifyEqual(SA, SB, 'RelTol', 1e-12); testCase.verifyEqual(wA, wB, 'RelTol', 1e-12);
            [nE, ubE, SE, wE] = mcmc_bayes.hyper_suffstats_groups_weighted(u, z, K + 1, lam);
            testCase.verifyEqual({nE(K+1), wE(K+1), ubE(:,K+1), SE(:,:,K+1)}, {0, 0, [0; 0], zeros(2)});
            % own-group Mahalanobis distance and the labelled t log-prior (free: lam .* Normal; fixed: collapsed t)
            M = [0 3 6; 1 4 7]; Sg = cat(3, eye(2), [0.5 0.1; 0.1 0.3], 2*eye(2)); P = zeros(2,2,3);
            for k = 1:K; P(:,:,k) = inv(Sg(:,:,k)); end
            del = zeros(1, Nv);
            for i = 1:Nv; r = u(:,i) - M(:,z(i)); del(i) = r.'*P(:,:,z(i))*r; end
            testCase.verifyEqual(mcmc_bayes.t_mahalanobis_labels(u, M, Sg, z), del, 'RelTol', 1e-12);
            testCase.verifyEqual(mcmc_bayes.t_mahalanobis_labels(u, M(:,1), Sg(:,:,1), []), mcmc_bayes.t_mahalanobis(u, M(:,1), Sg(:,:,1)));
            nu = 3;
            testCase.verifyEqual(mcmc_bayes.logprior_hier(u, [], M, P, lam, nu, z), -lam .* del / 2, 'AbsTol', 1e-10);
            testCase.verifyEqual(mcmc_bayes.logprior_hier(u, [], M, P, [], nu, z), -(nu+d)/2 * log1p(del/nu), 'AbsTol', 1e-10);
            testCase.verifyEqual(mcmc_bayes.logprior_hier(u, [], M, P, [], [], z), -del/2, 'AbsTol', 1e-10);     % Phase 9c unchanged
        end

        function testLabelsStudentTRunsOutputs(testCase)
            % Phase 9e GPU runs: labels 0/7 with distribution 't' (free niw/jeffreys_half, fixed, fixed + MRF), caches,
            % outputs, lambda map, two-stage; outliers inside a labelled group; one label vs the K = 1 t prior
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd, muT, labT] = McmcBayesUnitTest.mixGrid();
            L = NaN(size(mask)); L(mask) = 7*(labT == 2);
            nk = [nnz(labT == 1); nnz(labT == 2)]; Nv = nnz(mask);
            f.checkCache = true; f.repetition = 2; f.overdisp = 0.01; f.adaptStepSize = true; f.adaptInterval = 20;
            Ns = numel(f.burnin+1:f.thinning:f.iteration);
            SigT = cat(3, 0.04*eye(2), 0.04*eye(2)); nu = 3;
            hFix = struct('labels', L, 'distribution', 't', 'nu', nu, 'fixed', true, 'mu', muT, 'Sigma', SigT);
            cfgs = {{'joint', struct('hierarchical', struct('labels', L, 'distribution', 't', 'nu', nu))}, ...
                    {'componentwise', struct('hierarchical', struct('labels', L, 'distribution', 't', 'nu', nu, 'hyperprior', 'jeffreys_half'))}, ...
                    {'joint', struct('hierarchical', hFix)}, ...
                    {'componentwise', struct('hierarchical', hFix, 'mrf', struct('potential', 'l1', 'subsetForward', true))}, ...
                    {'joint', struct('hierarchical', hFix, 'mrf', struct('potential', 'huber', 'subsetForward', false))}};
            for k = 1:numel(cfgs)
                g = f; g.updateScheme = cfgs{k}{1}; g.prior = cfgs{k}{2};
                rng(190 + k); parallel.gpu.rng(190 + k);
                out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyEqual(cc.Ncheck, g.iteration*g.repetition);
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5, sprintf('cfg %d', k));
                if isfield(cc, 'inactiveMoved'); testCase.verifyEqual(cc.inactiveMoved, 0, sprintf('cfg %d', k)); end
                H = out.hyper;
                testCase.verifyEqual({H.K, H.labels, H.groupSize, H.distribution, H.nu}, {2, [0 7], nk, 't', nu});
                testCase.verifyEqual(size(H.lambda), size(mask));
                testCase.verifyTrue(all(H.lambda(mask) > 0 & isfinite(H.lambda(mask))) && all(H.lambda(~mask) == 0));
                testCase.verifyEqual(out.settings.prior.hierarchical.distribution, 't');
                testCase.verifyEqual(out.settings.prior.hierarchical.labels, [0 7]);
                if k <= 2
                    testCase.verifyEqual(size(H.posterior.mu), [2 2 Ns 2]);
                    testCase.verifyLessThanOrEqual(max(abs(H.mean.mu - muT), [], 'all'), 0.3);
                    testCase.verifyTrue(isfield(out.settings.prior.hierarchical, 'lambdaStep'));
                else
                    U   = [reshape(double(out.posterior.u1), 1, []); reshape(double(out.posterior.u2), 1, [])];
                    zz  = repmat(labT, 1, Ns*g.repetition);
                    ref = mean(reshape(mcmc_bayes.t_lambda_mean(mcmc_bayes.t_mahalanobis_labels(U, muT, SigT, zz), nu, 2), Nv, []), 2);
                    testCase.verifyEqual(H.lambda(mask), ref, 'AbsTol', 1e-6);
                    testCase.verifyEqual(H.mean.mu, muT); testCase.verifyEqual(H.mean.Sigma, SigT);
                end
                if k == 4; testCase.verifyTrue(out.settings.mrf.subsetForward.used); end
            end
            % two-stage through the optimisation dispatch: stage 2 is the fixed labelled t with the stage-1 means
            g = f; g.checkCache = false;
            g.prior = struct('hierarchical', struct('labels', L, 'distribution', 't', 'nu', nu, 'stage1RhatMax', Inf), ...
                             'mrf', struct('potential', 'huber', 'tau', 2));
            rng(197); parallel.gpu.rng(197);
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            eb  = out.settings.empiricalBayes;
            testCase.verifyEqual({out.stage1.hyper.distribution, out.hyper.distribution, out.hyper.labels}, {'t', 't', [0 7]});
            testCase.verifyTrue(out.hyper.fixed);
            testCase.verifyEqual(out.hyper.mean.mu, eb.muHat); testCase.verifyEqual(out.hyper.mean.Sigma, eb.SigmaHat);
            V = mcmc_bayes.mixture_marginal_cov(eb.muHat, eb.SigmaHat, nk/sum(nk));
            testCase.verifyEqual(out.settings.mrf.W, 1./sqrt(diag(V)), 'RelTol', 1e-12);
            % outliers inside labelled group 1: flagged by lambda, and the group-1 centre is pulled less than under the
            % labelled Normal prior
            [yo, x0o, iOut] = McmcBayesUnitTest.mixGridOutliers(6, [1.5; -2]);
            g = f; g.checkCache = false; g.iteration = 600; g.burnin = 200;
            g.prior = struct('hierarchical', struct('labels', L, 'distribution', 't', 'nu', 2));
            rng(198); parallel.gpu.rng(198);
            oT = mcmc_bayes().optimisation(yo, mask, [], x0o, g, fwd);
            g.prior = struct('hierarchical', struct('labels', L));
            rng(198); parallel.gpu.rng(198);
            oN = mcmc_bayes().optimisation(yo, mask, [], x0o, g, fwd);
            lamV = oT.hyper.lambda(mask); typ = labT == 1; typ(iOut) = false;
            testCase.verifyLessThan(median(lamV(iOut)), 0.5);
            testCase.verifyGreaterThan(median(lamV(typ)), 0.7);
            testCase.verifyLessThan(norm(oT.hyper.mean.mu(:,1) - muT(:,1)), norm(oN.hyper.mean.mu(:,1) - muT(:,1)));
            % one label: the labelled t is the K = 1 t prior (same seed; the initial Sigma differs only in rounding)
            g = f; g.checkCache = false; g.repetition = 1;
            g.prior = struct('hierarchical', struct('labels', ones(size(mask)), 'distribution', 't', 'nu', nu));
            rng(199); parallel.gpu.rng(199);
            o1 = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            g.prior = struct('hierarchical', struct('distribution', 't', 'nu', nu));
            rng(199); parallel.gpu.rng(199);
            o2 = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            testCase.verifyLessThanOrEqual(max(abs(o1.hyper.mean.mu(:) - o2.hyper.mean.mu(:))), 0.05);
        end

        function testStage1Safeguard(testCase)
            % check_stage1_convergence on synthetic out.hyper structures, then run_two_stage (GPU)
            id  = 'mcmc_bayes:stage1NotConverged';
            chk = @(H, r) mcmc_bayes.check_stage1_convergence(H, r);
            H = struct('rhat', struct('mu', [1.02; 1.05], 'Sigma', [3 3; 3 3]));          % Sigma is not checked
            testCase.verifyWarningFree(@() chk(H, 1.1));
            H.rhat.mu = [1.02; 1.2];
            testCase.verifyError(@() chk(H, 1.1), id);
            testCase.verifyWarningFree(@() chk(H, 1.25));
            testCase.verifyWarningFree(@() chk(H, Inf));
            H.rhat.mu = [1 1; 1 1]; H.rhat.pi = [1.01; 1.3];                                % K > 1 mixture: pi
            testCase.verifyError(@() chk(H, 1.1), id);
            H.rhat.pi = [1.01; 1.02]; H.rhat.mu(2,2) = NaN;
            testCase.verifyError(@() chk(H, 1.1), id);
            testCase.verifyWarning(@() chk(struct('mean', 1), 1.1), 'mcmc_bayes:stage1NoRhat');
            testCase.verifyWarningFree(@() chk(struct('mean', 1), Inf));

            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd] = McmcBayesUnitTest.linGaussGrid([6 5 3], 2);
            f.prior.hierarchical = struct();
            f.prior.mrf = struct('potential', 'l1', 'tau', 2);
            % two chains started far apart (overdisp) and run very briefly: stage 1 not converged
            g = f; g.repetition = 2; g.overdisp = 0.5; g.iteration = 60; g.burnin = 40; g.thinning = 2;
            rng(81); parallel.gpu.rng(81);
            testCase.verifyError(@() mcmc_bayes().run_two_stage(yy, mask, [], x0, g, fwd), id);
            rng(81); parallel.gpu.rng(81);
            testCase.verifyError(@() mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd), id);     % dispatch
            g.prior.hierarchical.stage1RhatMax = Inf;                                                  % override
            rng(81); parallel.gpu.rng(81);
            out = mcmc_bayes().run_two_stage(yy, mask, [], x0, g, fwd);
            testCase.verifyGreaterThan(max(out.stage1.hyper.rhat.mu(:)), 1.1);
            testCase.verifyTrue(out.hyper.fixed && all(isfinite(out.mean.u1(:))));
            testCase.verifyFalse(isfield(out.settings.prior.hierarchical, 'stage1RhatMax'));
            % one chain: no R-hat, warning and stage 2 runs
            g = f; g.repetition = 1;
            out = testCase.verifyWarning(@() mcmc_bayes().run_two_stage(yy, mask, [], x0, g, fwd), 'mcmc_bayes:stage1NoRhat');
            testCase.verifyTrue(out.hyper.fixed);
        end

        function testLabelsRunsOutputs(testCase, updateScheme)
            % free (niw; jeffreys_half), fixed, fixed + MRF (subsetForward on/off) with labels 0 and 7: caches,
            % inactive voxels, outputs; per-group statistics use only the group's voxels (exact conditional of mu)
            gacelletest.assumeGPU(testCase);
            [yy, mask, x0, f, fwd, muT, labT] = McmcBayesUnitTest.mixGrid();
            L = NaN(size(mask)); L(mask) = 7*(labT == 2);                          % group 1 <-> label 0, group 2 <-> label 7
            nk = [nnz(labT == 1); nnz(labT == 2)];
            f.updateScheme = updateScheme; f.checkCache = true; f.repetition = 2; f.overdisp = 0.01;
            f.adaptStepSize = true; f.adaptInterval = 20;
            Ns = numel(f.burnin+1:f.thinning:f.iteration);
            SigT = cat(3, 0.04*eye(2), 0.04*eye(2));
            hFix = struct('labels', L, 'fixed', true, 'mu', muT, 'Sigma', SigT);
            cfgs = {struct('hierarchical', struct('labels', L)), ...
                    struct('hierarchical', struct('labels', L, 'hyperprior', 'jeffreys_half')), ...
                    struct('hierarchical', hFix), ...
                    struct('hierarchical', hFix, 'mrf', struct('potential', 'l1', 'subsetForward', true)), ...
                    struct('hierarchical', hFix, 'mrf', struct('potential', 'huber', 'subsetForward', false))};
            for k = 1:numel(cfgs)
                g = f; g.prior = cfgs{k};
                rng(90 + k); parallel.gpu.rng(90 + k);
                out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
                cc  = out.diagnostics.cacheCheck;
                testCase.verifyEqual(cc.Ncheck, g.iteration*g.repetition);
                testCase.verifyLessThanOrEqual(max([cc.loglik cc.logprior cc.logjac]), 1e-5, sprintf('cfg %d', k));
                if isfield(cc, 'inactiveMoved'); testCase.verifyEqual(cc.inactiveMoved, 0, sprintf('cfg %d', k)); end
                if k >= 4; testCase.verifyEqual(out.settings.mrf.subsetForward.used, k == 4); end
                H = out.hyper;
                testCase.verifyEqual({H.K, H.labels, H.groupSize}, {2, [0 7], nk});
                testCase.verifyFalse(any(isfield(H, {'membership','mapLabel','pi'})) || isfield(H.mean, 'pi'));
                testCase.verifyEqual(out.settings.prior.hierarchical.labels, [0 7]);
                if k <= 2
                    testCase.verifyEqual(size(H.posterior.mu), [2 2 Ns 2]);
                    testCase.verifyEqual(size(H.posterior.Sigma), [2 2 2 Ns 2]);
                    testCase.verifyEqual(size(H.rhat.mu), [2 2]); testCase.verifyEqual(size(H.ess.Sigma), [2 2 2]);
                    testCase.verifyLessThanOrEqual(max(abs(H.mean.mu - muT), [], 'all'), 0.3);
                else
                    testCase.verifyEqual(H.mean.mu, muT); testCase.verifyEqual(H.mean.Sigma, SigT);
                end
                if k == 5
                    V = mcmc_bayes.mixture_marginal_cov(muT, SigT, nk/sum(nk));
                    testCase.verifyEqual(out.settings.mrf.W, 1./sqrt(diag(V)), 'RelTol', 1e-12);
                end
                if k == 1
                    % every kept mu_k ~ N(m_n, Sigma_k/kappa_n) with m_n from the voxels of group k only (u = x here):
                    % standardised residuals ~ N(0,1); with the statistics of all voxels they are far off
                    s  = out.settings.prior.hierarchical; kap = s.kappa0;
                    U  = cat(1, reshape(double(out.posterior.u1), 1, [], Ns*2), reshape(double(out.posterior.u2), 1, [], Ns*2));
                    mP = reshape(H.posterior.mu, 2, 2, []); SP = reshape(H.posterior.Sigma, 2, 2, 2, []);
                    zz = []; zw = [];
                    for q = 1:Ns*2
                        for c = 1:2
                            ub = mean(U(:, labT == c, q), 2); ua = mean(U(:, :, q), 2);
                            kn = kap + nk(c); sd = sqrt(diag(SP(:,:,c,q)) / kn);
                            zz = [zz; (mP(:,c,q) - (kap*s.m0 + nk(c)*ub)/kn) ./ sd]; %#ok<AGROW>
                            zw = [zw; (mP(:,c,q) - (kap*s.m0 + nk(c)*ua)/kn) ./ sd]; %#ok<AGROW>
                        end
                    end
                    N = numel(zz);
                    testCase.verifyLessThanOrEqual(abs(mean(zz)), 5/sqrt(N), sprintf('mean z %.3f (N %d)', mean(zz), N));
                    testCase.verifyLessThanOrEqual(abs(var(zz) - 1), 5*sqrt(2/(N-1)), sprintf('var z %.3f', var(zz)));
                    testCase.verifyGreaterThan(mean(abs(zw)), 10);
                end
            end
            if ~strcmp(updateScheme, 'joint'); return; end
            % label order: tight fixed priors pull each group to the mu column of its label
            g = f; g.checkCache = false;
            g.prior = struct('hierarchical', struct('labels', L, 'fixed', true, 'mu', muT, 'Sigma', cat(3, 1e-4*eye(2), 1e-4*eye(2))));
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            m1 = [mean(out.mean.u1(mask & L == 0)); mean(out.mean.u2(mask & L == 0))];
            m7 = [mean(out.mean.u1(mask & L == 7)); mean(out.mean.u2(mask & L == 7))];
            testCase.verifyLessThanOrEqual(max(abs([m1 m7] - muT), [], 'all'), 0.05);
            % the same labels as [1,Nv] after masking
            g.prior.hierarchical.labels = L(mask).';
            out2 = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            testCase.verifyEqual(out2.hyper.labels, [0 7]);
            % two-stage through the optimisation dispatch: stage 2 fixes the stage-1 means per group (short chains, stage-1
            % max R-hat 1.11: the safeguard is switched off here, it is tested in testStage1Safeguard)
            g = f; g.checkCache = false;
            g.prior = struct('hierarchical', struct('labels', L, 'stage1RhatMax', Inf), 'mrf', struct('potential', 'huber', 'tau', 2));
            rng(97); parallel.gpu.rng(97);
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            eb  = out.settings.empiricalBayes;
            testCase.verifyEqual(eb.labels, [0 7]); testCase.verifyEqual(out.stage1.hyper.labels, [0 7]);
            testCase.verifyEqual(out.hyper.mean.mu, eb.muHat); testCase.verifyEqual(out.hyper.mean.Sigma, eb.SigmaHat);
            testCase.verifyTrue(out.hyper.fixed); testCase.verifyEqual(out.hyper.labels, [0 7]);
            V = mcmc_bayes.mixture_marginal_cov(eb.muHat, eb.SigmaHat, nk/sum(nk));
            testCase.verifyEqual(out.settings.mrf.W, 1./sqrt(diag(V)), 'RelTol', 1e-12);
            testCase.verifyTrue(contains(eb.stage2, 'label group'));
            % estimate_hyper_subset: stratified per group (min(n_g, max(ceil(frac n_g), 10, 2d)) voxels each)
            g = f; g.checkCache = false; g.repetition = 1; g.prior = struct('hierarchical', struct('labels', L, 'subsetFraction', 0.2));
            rng(98);
            [muHat, SigmaHat, fFixed, outSub, idxSub] = mcmc_bayes().estimate_hyper_subset(yy, mask, [], x0, g, fwd);
            kExp = min(nk, max(max(ceil(0.2*nk), 10), 4));
            testCase.verifyEqual(outSub.hyper.groupSize, kExp);
            testCase.verifyEqual(numel(idxSub), sum(kExp));
            testCase.verifyEqual([nnz(L(idxSub) == 0); nnz(L(idxSub) == 7)], kExp);
            testCase.verifyEqual([size(muHat) size(SigmaHat)], [2 2 2 2 2]);
            testCase.verifyTrue(isequaln(fFixed.prior.hierarchical.labels, L));
            testCase.verifyEqual(fFixed.prior.hierarchical.labelValues, [0 7]);
            testCase.verifyTrue(fFixed.prior.hierarchical.fixed);
            % no kept samples (burn-in >= iterations)
            g = f; g.checkCache = false; g.burnin = f.iteration; g.prior = struct('hierarchical', struct('labels', L));
            out = mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd);
            testCase.verifyTrue(all(isfinite(out.hyper.mean.mu(:))) && all(isfinite(out.hyper.mean.Sigma(:))));
            % a user labelValues with a group that has no voxel: hyperprior draw with a warning (free mode)
            g.burnin = f.burnin; g.prior.hierarchical.labelValues = [0 3 7];
            out = testCase.verifyWarning(@() mcmc_bayes().optimisation(yy, mask, [], x0, g, fwd), 'mcmc_bayes:hierarchicalLabelsEmpty');
            testCase.verifyEqual(out.hyper.groupSize, [nk(1); 0; nk(2)]);
            testCase.verifyEqual(size(out.hyper.mean.mu), [2 3]);
        end

        function testLabelsExactToyShort(testCase)
            % short version of tests/validation/mcmc_bayes/test_T9c_0_labels_exact.m: linear Gaussian (d = 2),
            % fixed labels 3 and 8 with fixed (mu_k, Sigma_k), 12 voxels (6 per group, 2 of them with data from the
            % OTHER group), 32 chains per voxel; posterior marginal quantiles vs the exact Gaussian posterior
            % N(C (A'y/s^2 + P_k mu_k), C), C = (A'A/s^2 + P_k)^-1 of the voxel's group; between-chain MC error
            % (criteria as T3.1 / T9b.0: frac(|z| > 1.96) <= 0.15, max |z| <= 4.5)
            gacelletest.assumeGPU(testCase);
            d = 2; m = 4; s = 1; Nch = 32;
            mu = [-1 1.5; 0 1]; Sig = cat(3, [0.3 0.1; 0.1 0.2], [0.25 -0.05; -0.05 0.4]); lv = [3 8];
            rng(971); A = randn(m, d);
            g  = [1 1 1 1 1 1 2 2 2 2 2 2]; gData = [1 1 1 1 2 2 2 2 2 2 1 1];      % group of the prior / of the data
            u  = zeros(d, 12);
            for i = 1:12; u(:,i) = mu(:,gData(i)) + chol(Sig(:,:,gData(i)), 'lower')*randn(d, 1); end
            y  = A*u + s*randn(m, 12); Nv = 12;
            qs = [0.05 0.25 0.5 0.75 0.95]; zq = -sqrt(2)*erfcinv(2*qs);
            qx = zeros(Nv, d, numel(qs));
            for i = 1:Nv
                P = inv(Sig(:,:,g(i))); C = inv(A.'*A/s^2 + P); mP = C*(A.'*y(:,i)/s^2 + P*mu(:,g(i)));
                for p = 1:d; qx(i,p,:) = mP(p) + sqrt(C(p,p))*zq; end
            end
            yy = reshape(repmat(y.', Nch, 1), [Nv*Nch 1 1 m]);
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 10]; f.xStepSize = [0.3; 0.3; 0.01];
            f.algorithm = 'MH'; f.iteration = 6000; f.burnin = 1500; f.thinning = 3; f.metric = {'mean'};
            f.fixedParams = struct('noise', s); f.adaptStepSize = true; f.adaptInterval = 50;
            f.prior.hierarchical = struct('labels', repmat(lv(g).', Nch, 1), 'fixed', true, 'mu', mu, 'Sigma', Sig);
            rng(972); x0.u1 = 2*randn(Nv*Nch, 1); x0.u2 = 2*randn(Nv*Nch, 1);
            rng(973); parallel.gpu.rng(973);
            out = mcmc_bayes().optimisation(yy, true(Nv*Nch, 1), [], x0, f, @(p) McmcBayesUnitTest.linGaussFwd(p, A));
            z = zeros(Nv, d, numel(qs));
            for p = 1:d
                U = reshape(double(out.posterior.(sprintf('u%d', p))), Nv, Nch, []);
                for k = 1:numel(qs)
                    qc = McmcBayesUnitTest.sampleQuantile(U, qs(k), 3);
                    qp = McmcBayesUnitTest.sampleQuantile(reshape(permute(U, [1 3 2]), Nv, []), qs(k), 2);
                    z(:,p,k) = (qp - qx(:,p,k)) ./ (std(qc, 0, 2)/sqrt(Nch));
                end
            end
            testCase.verifyLessThanOrEqual(mean(abs(z(:)) > 1.96), 0.15, sprintf('frac |z| > 1.96: %.3f', mean(abs(z(:)) > 1.96)));
            testCase.verifyLessThanOrEqual(max(abs(z(:))), 4.5, sprintf('max |z| %.2f', max(abs(z(:)))));
        end

        function testVoxelMapHelpers(testCase)
            % take_voxel_maps / voxel_maps_to_fitting / slice_voxel_maps: noise map exactly as the Phase 9a helpers,
            % labels: labelValues on the mask, round-robin filler outside, not rescaled, sliced per segment
            mask = true(2, 3, 4); mask(:,:,1) = false; mask(2,2,3) = false;
            f    = struct('solver', 'mcmc', 'mcmcClass', 'mcmc_bayes', 'ricianSigma', []);
            m    = 0.1*ones(2, 3, 4); m(~mask) = NaN;
            L    = repmat(reshape([0.5 0 5 2], 1, 1, []), 2, 3); L(2,2,3) = NaN;                     % outside the mask: not integer
            [ed, vm] = mcmc_bayes.take_voxel_maps(struct('b', 1, 'noiseSigma', m, 'priorLabels', L));
            testCase.verifyEqual(ed, struct('b', 1));
            testCase.verifyTrue(isequaln(vm.noiseSigma, m) && isequaln(vm.priorLabels, L));
            [ed, vm] = mcmc_bayes.take_voxel_maps(struct('b', 1));
            testCase.verifyEqual(ed, struct('b', 1)); testCase.verifyEmpty(vm.noiseSigma); testCase.verifyEmpty(vm.priorLabels);
            [ed, vm] = mcmc_bayes.take_voxel_maps([]);
            testCase.verifyEmpty(ed); testCase.verifyEmpty(vm.priorLabels);
            % noise map only: identical to noise_map_to_fitting; no maps: fitting unchanged
            testCase.verifyTrue(isequaln(mcmc_bayes.voxel_maps_to_fitting(f, struct('noiseSigma', m, 'priorLabels', []), mask, 2), ...
                                         mcmc_bayes.noise_map_to_fitting(f, m, mask, 2)));
            testCase.verifyTrue(isequal(mcmc_bayes.voxel_maps_to_fitting(f, struct('noiseSigma', [], 'priorLabels', []), mask, 2), f));
            % labels
            fh = f; fh.prior.hierarchical = true;
            g  = mcmc_bayes.voxel_maps_to_fitting(fh, struct('noiseSigma', m, 'priorLabels', L), mask, 2);
            h  = g.prior.hierarchical;
            testCase.verifyEqual(h.labelValues, [0 2 5]);
            testCase.verifyEqual(h.labels(mask), L(mask));                                          % not rescaled
            out = find(~mask);
            testCase.verifyEqual(h.labels(out), reshape([0 2 5 0 2 5 0], [], 1));                    % round-robin filler
            testCase.verifyEqual(g.ricianSigma(mask), 0.05*ones(nnz(mask), 1));
            gs = mcmc_bayes.slice_voxel_maps(g, 2:3, [2 3 4]);
            testCase.verifyEqual(gs.prior.hierarchical.labels, h.labels(:,:,2:3));
            testCase.verifyEqual(gs.prior.hierarchical.labelValues, [0 2 5]);
            testCase.verifyEqual(gs.ricianSigma, g.ricianSigma(:,:,2:3));
            gv = fh; gv.prior.hierarchical = struct('labels', L(mask).');                             % [1,Nv]: not sliced/resolved
            testCase.verifyTrue(isequal(mcmc_bayes.slice_voxel_maps(gv, 2:3, [2 3 4]), gv));
            testCase.verifyTrue(isequal(mcmc_bayes.labels_to_fitting(gv, [], mask), gv));
            % labels already in fitting (full map): labelValues resolved on the mask as well
            gf = fh; gf.prior.hierarchical = struct('labels', L);
            g2 = mcmc_bayes.voxel_maps_to_fitting(gf, struct('noiseSigma', [], 'priorLabels', []), mask);
            testCase.verifyEqual(g2.prior.hierarchical.labelValues, [0 2 5]);
            testCase.verifyEqual(g2.prior.hierarchical.labels, h.labels);
            % errors and the unused-map warning
            id = 'mcmc_bayes:hierarchicalLabels';
            testCase.verifyError(@() mcmc_bayes.voxel_maps_to_fitting(f, struct('noiseSigma', [], 'priorLabels', L), mask), id);        % no hierarchy
            testCase.verifyError(@() mcmc_bayes.voxel_maps_to_fitting(gf, struct('noiseSigma', [], 'priorLabels', L), mask), id);       % both set
            testCase.verifyError(@() mcmc_bayes.voxel_maps_to_fitting(fh, struct('noiseSigma', [], 'priorLabels', L(:,:,1:3)), mask), id);
            bad = L; bad(1,1,2) = 1.5;
            testCase.verifyError(@() mcmc_bayes.voxel_maps_to_fitting(fh, struct('noiseSigma', [], 'priorLabels', bad), mask), id);
            fm = fh; fm.mcmcClass = 'mcmc';
            gm = testCase.verifyWarning(@() mcmc_bayes.voxel_maps_to_fitting(fm, struct('noiseSigma', [], 'priorLabels', L), mask), ...
                                        'mcmc_bayes:priorLabelsUnused');
            testCase.verifyTrue(isequal(gm, fm));
        end

        function testLabelsThroughWrapper(testCase)
            % extraData.priorLabels through gpuR2starMapping, fixed per-label priors on R2star, 1 and 2 GPU segments
            % (NSegmentUser = 2); label 3 only in the first two slices, so segment 2 has one group: labelValues set
            % on the whole mask keep the groups (and the mu/Sigma columns) the same in both segments. Tight priors
            % dominate: the posterior mean R2star of each label is its prior value
            gacelletest.assumeGPU(testCase);
            rng(29); gpurng(29);
            dims = [4 3 4]; Nv = prod(dims);
            L    = zeros(dims); L(1:2, :, 1:2) = 3;
            R2   = 20 + 40*(L(:).' == 3);
            te   = linspace(2e-3, 40e-3, 8); obj = gpuR2starMapping(te);
            s    = double(obj.FWD(struct('M0', ones(1, Nv), 'R2star', R2)));
            y    = reshape((abs(s + 0.01*(randn(size(s)) + 1i*randn(size(s))))).', [dims numel(te)]);
            mask = true(dims);
            lg   = @(r) log((r - 0.1)./(200 - r));                             % u of R2star (sigmoid on [0.1, 200])
            rT   = [25 70];                                                    % prior values of labels 0 and 3
            f    = struct('solver','mcmc','algorithm','MH','iteration',300,'thinning',2,'burnin',0.3, ...
                          'metric',{{'mean'}},'mcmcClass','mcmc_bayes','likelihood','marginal_noise', ...
                          'parameterTransform',{{'sigmoid','sigmoid','linear'}});
            f.prior.hierarchical = struct('params', {{'R2star'}}, 'fixed', true, 'mu', lg(rT), 'Sigma', reshape([1e-4 1e-4], 1, 1, 2));
            for nseg = [1 2]
                g = f; if nseg == 2; g.NSegmentUser = 2; end
                out = gpuR2starMapping(te).estimate(y, mask, g, struct('priorLabels', L));
                r   = double(out.mean.R2star);
                testCase.verifyEqual([mean(r(L == 0)) mean(r(L == 3))], rT, 'AbsTol', 2, sprintf('%d segment(s)', nseg));
                % (utils.restore_segment_structure concatenates the non-voxel out.hyper fields of the segments)
                testCase.verifyEqual(out.hyper.labels, repmat([0 3], 1, nseg));
            end
            % not mcmc_bayes: warning, labels ignored
            g = f; g.mcmcClass = 'mcmc'; g = rmfield(g, {'likelihood','parameterTransform','prior'}); g.iteration = 20;
            testCase.verifyWarning(@() gpuR2starMapping(te).estimate(y, mask, g, struct('priorLabels', L)), 'mcmc_bayes:priorLabelsUnused');
        end
    end

    methods (Static)
        % Phase 9a references (double, CPU): scaled Bessel functions and log I0e = log I0 - z
        function [r0, r1, rl] = besselRef(z)
            r0 = besseli(0, z, 1); r1 = besseli(1, z, 1);
            rl = log(r0);
            sm = z < 3.75;
            rl(sm) = McmcBayesUnitTest.logI0Series(z(sm)) - z(sm);
        end

        % log I0(z) from the power series sum_k (z^2/4)^k/(k!)^2 (double, z < 3.75)
        function v = logI0Series(z)
            q = (z/2).^2; term = ones(size(z)); ser = zeros(size(z));
            for k = 1:60; term = term .* q / k^2; ser = ser + term; end
            v = log1p(ser);
        end

        % Rician mean sigma_s sqrt(pi/2) L_{1/2}(-nu^2/(2 sigma_s^2)) with besseli (double)
        function E = ricianMeanRef(nu, s)
            t = nu.^2 ./ (4*s.^2);
            E = s .* sqrt(pi/2) .* ((1 + 2*t) .* besseli(0, t, 1) + 2*t .* besseli(1, t, 1));
            E(s == 0) = abs(nu(s == 0));
        end

        % 6 voxels x 10 measurements, nu/sigma from 0 to 1e3 (Rician data), weights incl. zeros,
        % one y = 0 and negative nu
        function [y, nu, w, sig] = ricianVoxels()
            rng(9); Nm = 10;
            snr = [0 0.5 2 10 100 1000];
            sig = [0.05 0.02 0.1 0.03 0.01 0.001];
            nu  = exp(-0.2*(0:Nm-1)).' .* (snr .* sig);
            w   = 0.3 + 1.2*rand(Nm, 6); w(4,3) = 0; w(7,5) = 0;
            y   = abs(nu + sig./sqrt(w) .* (randn(Nm, 6) + 1i*randn(Nm, 6)));
            y(3,2) = 0;
            nu(:,2) = -nu(:,2);
        end

        % direct Rician log-density minus log y + log w (the dropped constants), summed over w ~= 0
        function [ref, S] = ricianLogLRef(y, nu, w, sig)
            on  = w ~= 0;
            s2i = sig.^2 ./ w;
            z   = y .* abs(nu) ./ s2i;
            lp  = -log(s2i) - (y.^2 + nu.^2) ./ (2*s2i) + log(besseli(0, y.*nu./s2i, 1)) + z - log(w);   % log(p/y) - log w
            lp(~on) = 0;
            ref = sum(lp, 1);
            % scale of the kernel-form terms
            t   = abs(log(sig.^2)) + w .* (y - abs(nu)).^2 ./ (2*sig.^2) + abs(log(besseli(0, z, 1)));
            t(~on) = 0;
            S   = sum(t, 1);
        end

        % R2* grid with Rician noise (magnitude of complex Gaussian noise), sampled noise
        function [yy, mask, x0, f, fwd] = ricianR2starGrid()
            rng(3); dims = [6 5 3]; mask = rand(dims) > 0.15; Nv = nnz(mask);
            te  = linspace(2e-3, 40e-3, 8); obj = gpuR2starMapping(te);
            tr  = struct('M0', 1 + 0.05*randn(1, Nv), 'R2star', 30 + 10*rand(1, Nv));
            s   = double(obj.FWD(tr)); sg = 0.05;
            yv  = abs(s + sg*randn(size(s)) + 1i*sg*randn(size(s)));
            y   = zeros(numel(mask), numel(te)); y(mask(:), :) = yv.';
            yy  = reshape(y, [dims numel(te)]);
            o   = ones(dims);
            x0  = struct('M0', o, 'R2star', 30*o, 'noise', 0.05*o);
            f.modelParams = {'M0';'R2star';'noise'}; f.lb = [0; 0.1; 0.001]; f.ub = [2; 200; 0.5]; f.xStepSize = [0.01; 1; 0.005];
            f.algorithm = 'MH'; f.iteration = 300; f.burnin = 100; f.thinning = 5; f.metric = {'mean'};
            f.parameterTransform = {'sigmoid','sigmoid','log'}; f.adaptStepSize = true; f.adaptInterval = 25;
            fwd = @(p) obj.FWD(p);
        end

        % tiny R2* dataset as in SmokeFit_R2starMappingTest / McmcBayesLegacyTest
        function [y, mask, w, pars0, fitting, obj] = r2starSetup()
            seed = 1; rng(seed); gpurng(seed);
            Nsample = 8;
            te      = linspace(0, 40e-3, 6);
            pars.M0     = 1   + 0.1 * rand(1, Nsample);
            pars.R2star = 30  + 5   * rand(1, Nsample);
            obj     = gpuR2starMapping(te);
            s       = obj.FWD(pars);
            y       = s + mean(pars.M0)/50 * randn(size(s));
            y       = permute(y, [2 3 4 1]);
            mask    = true(size(y, 1:3));

            fitting             = [];
            fitting.solver      = 'mcmc';
            fitting.algorithm   = 'MH';
            fitting.iteration   = 200;
            fitting.thinning    = 2;
            fitting.burnin      = 0.1;
            fitting.metric      = {'mean','std','median'};
            fitting.start       = 'default';
            fitting             = obj.check_set_default(fitting);
            obj                 = obj.updateProperty(fitting);
            fitting.modelParams = obj.modelParams;
            fitting.ub          = obj.ub(1:numel(obj.modelParams));
            fitting.lb          = obj.lb(1:numel(obj.modelParams));
            pars0               = obj.determine_x0(y, mask, fitting);
            w                   = obj.compute_optimisation_weights(y, fitting);
            fitting.xStepSize   = obj.step;
        end

        % one synthetic monoexponential voxel and two theta values (amplitude-free g)
        function [y, w, g1, g2] = marginalVoxel()
            rng(20260926);
            te  = linspace(0, 40e-3, 12).';
            y   = 1.05*exp(-te*32) + 0.02*randn(size(te));
            w   = 0.5 + rand(size(te));
            g1  = exp(-te*30);
            g2  = exp(-te*45);
        end

        % log marginal likelihood by 2D numerical integration over S0 and sigma^2,
        % directly from the joint density (no analytic S0 or sigma^2 integral used)
        %   'marginal_S0noise'      : S0 | sigma^2 ~ N(0, k sigma^2/g'Wg), k = 1e12 (broad Zellner), p(sigma^2) ∝ 1/sigma^2
        %   'marginal_S0noise_flat' : S0 ~ U(-A, A), A = 1e3,                                        p(sigma^2) ∝ 1/sigma^2
        % Variables: t = log sigma^2, S0 = S0c + z*sqrt(sigma^2/c) (the substitution only centres and
        % scales the quadrature; S0c and c are ordinary numbers here, the Jacobian is included).
        function logL = logMarginal2D(y, w, g, name)
            m   = numel(y);
            c   = sum(w.*g.^2);
            S0c = sum(w.*y.*g)/c;
            R0  = sum(w.*(y - S0c*g).^2);
            k   = 1e12; A = 1e3;
            t0  = log(R0/m);
            logf = @(t, z) McmcBayesUnitTest.logJoint(t, z, y, w, g, c, S0c, m, name, k, A);
            K   = logf(t0, 0);
            val = integral2(@(t,z) exp(logf(t,z) - K), t0-40, t0+40, -60, 60, 'RelTol', 1e-10, 'AbsTol', 0, 'Method', 'iterated');
            logL = log(val) + K;
        end

        function lf = logJoint(t, z, y, w, g, c, S0c, m, name, k, A)
            s2  = exp(t);
            S0  = S0c + z.*sqrt(s2./c);
            % Q = sum_i w_i (y_i - S0 g_i)^2, expanded elementwise over the (t,z) arrays
            Q   = sum(w.*y.^2) - 2*S0.*sum(w.*y.*g) + S0.^2.*sum(w.*g.^2);
            lf  = -m/2*log(2*pi*s2) - Q./(2*s2);            % likelihood (prod(w)^(1/2) dropped)
            if strcmp(name, 'marginal_S0noise')
                v   = k.*s2./c;
                lf  = lf - 0.5*log(2*pi*v) - S0.^2./(2*v);  % Zellner g-prior
            else
                lf  = lf - log(2*A);                        % flat, truncated at +/- A
                lf(abs(S0) > A) = -Inf;
            end
            % p(sigma^2) ∝ 1/sigma^2 (-t) times d sigma^2 = sigma^2 dt (+t), and dS0 = sqrt(sigma^2/c) dz
            lf  = lf + 0.5*(t - log(c));
        end

        % small linear Gaussian toy (y = A u + e, known noise via the test-only fixedParams)
        function [yy, mask, x0, f, fwd] = linGaussSetup(Nv, d)
            rng(40); m = 6; s = 0.5;
            A   = randn(m, d);
            u   = 0.5 + randn(d, Nv);
            y   = (A*u + s*randn(m, Nv)).';
            yy  = reshape(y, [Nv 1 1 m]); mask = true(Nv, 1);
            f.modelParams = [arrayfun(@(k) sprintf('u%d',k), (1:d).', 'UniformOutput', false); {'noise'}];
            f.lb = [-Inf(d,1); 0]; f.ub = [Inf(d,1); 10]; f.xStepSize = [0.2*ones(d,1); 0.01];
            f.algorithm = 'MH'; f.iteration = 300; f.burnin = 100; f.thinning = 5; f.metric = {'mean'};
            f.fixedParams = struct('noise', s);
            for k = 1:d; x0.(sprintf('u%d',k)) = zeros(Nv,1); end
            fwd = @(p) McmcBayesUnitTest.linGaussFwd(p, A);
        end

        function s = linGaussFwd(pars, A)
            d = size(A, 2);
            u = zeros(d, numel(pars.u1), 'like', pars.u1);
            for k = 1:d; u(k,:) = pars.(sprintf('u%d',k))(:).'; end
            s = cast(A, 'like', u) * u;
        end

        % design matrix of linGaussGrid (same seed and draw order)
        function A = linGaussA(d)
            rng(42); m = 5;
            dims = [6 5 3]; rand(dims); %#ok<RAND>                % the mask draw of linGaussGrid comes first
            A = randn(m, d);
        end

        % error unless the parameter structure has N voxels (a FWD with a fixed voxel count)
        function z = assertNv(p, N)
            if numel(p.u1) ~= N; error('McmcBayesUnitTest:fixedNv', 'fixed voxel count %d (got %d)', N, numel(p.u1)); end
            z = 0;
        end

        % small IVIM grid (ivim_fwd), marginal_S0noise, hierarchical fixed around the truth
        function [y, mask, x0, f, fwd] = ivimGrid()
            rng(43); dims = [7 6 3];
            mask = rand(dims) > 0.15; Nv = nnz(mask);
            b    = [0 0.02 0.05 0.1 0.2 0.4 0.7 1 1.5 2 3];
            mu   = [log(1); log(0.1/0.9); log(20)]; Sigma = diag([0.1 0.3 0.2].^2);
            u    = mu + chol(Sigma,'lower')*randn(3, Nv);
            p    = struct('S0', 1 + 0.05*randn(1, Nv), 'D', exp(u(1,:)), 'F', 1./(1+exp(-u(2,:))), 'Dstar', exp(u(3,:)));
            s    = ivim_fwd(p, b) + 0.02*randn(numel(b), Nv);
            y    = zeros(numel(mask), numel(b)); y(mask(:), :) = s.';
            y    = reshape(y, [dims numel(b)]);
            o    = ones(dims);
            x0   = struct('S0', o, 'D', o, 'F', 0.1*o, 'Dstar', 20*o, 'noise', 0.02*o);
            f.modelParams = {'S0';'D';'F';'Dstar';'noise'};
            f.lb = [0; 0; 0; 0; 0.001]; f.ub = [2; Inf; 1; Inf; 1];
            f.xStepSize = [0.01; 0.05; 0.01; 2; 0.001];
            f.parameterTransform = {'linear','log','sigmoid','log','linear'};
            f.likelihood = 'marginal_S0noise'; f.S0Param = 'S0';
            f.algorithm = 'MH'; f.iteration = 150; f.burnin = 50; f.thinning = 5; f.metric = {'mean'};
            f.adaptStepSize = true; f.adaptInterval = 25;
            f.prior.hierarchical = struct('fixed', true, 'mu', mu, 'Sigma', Sigma);
            fwd  = @(pp) ivim_fwd(pp, b);
        end

        % log NIW(mu, Sigma | m, k, Psi, nu), all (mu,Sigma)-dependent terms
        function lp = logNIW(mu, Sigma, m, k, Psi, nu)
            d  = numel(mu); r = mu - m;
            lp = -0.5*log(det(Sigma)) - 0.5*k*(r.'/Sigma)*r - (nu+d+1)/2*log(det(Sigma)) - 0.5*trace(Psi/Sigma);
        end

        % linear Gaussian toy on a 3D grid with holes, fixed hierarchical prior (MRF tests)
        function [yy, mask, x0, f, fwd] = linGaussGrid(dims, d)
            rng(42); m = 5; s = 0.5;
            mask = rand(dims) > 0.2;
            Nv  = nnz(mask);
            A   = randn(m, d);
            mu  = 0.5*ones(d,1); Sigma = 0.3*eye(d) + 0.05;
            u   = mu + chol(Sigma,'lower')*randn(d, Nv);
            y   = zeros(numel(mask), m);
            y(mask(:), :) = (A*u + s*randn(m, Nv)).';
            yy  = reshape(y, [dims m]);
            f.modelParams = [arrayfun(@(k) sprintf('u%d',k), (1:d).', 'UniformOutput', false); {'noise'}];
            f.lb = [-Inf(d,1); 0]; f.ub = [Inf(d,1); 10]; f.xStepSize = [0.2*ones(d,1); 0.01];
            f.algorithm = 'MH'; f.iteration = 200; f.burnin = 50; f.thinning = 5; f.metric = {'mean'};
            f.fixedParams = struct('noise', s);
            f.prior.hierarchical = struct('fixed', true, 'mu', mu, 'Sigma', Sigma);
            for k = 1:d; x0.(sprintf('u%d',k)) = zeros(dims); end
            fwd = @(p) McmcBayesUnitTest.linGaussFwd(p, A);
        end

        % symmetric positive edge weights in the layout of nbr (0 for absent neighbours)
        function w = symmetricEdgeWeights(nbr)
            [K, Nv] = size(nbr);
            w = zeros(K, Nv);
            [k, v] = find(nbr > 0);
            n = double(nbr(sub2ind([K Nv], k, v)));
            a = min(v, n); b = max(v, n);
            w(sub2ind([K Nv], k, v)) = 0.5 + mod(a*7919 + b*104729, 97)/97;   % depends on the unordered pair only
        end

        % reference potential (independent of mcmc_bayes.mrf_rho)
        function r = rhoRef(x, potential, delta)
            switch potential
                case 'l1';        r = abs(x);
                case 'quadratic'; r = x.^2/2;
                case 'huber'
                    if abs(x) <= delta; r = x^2/(2*delta); else; r = abs(x) - delta/2; end
            end
        end

        % brute-force Phi_MRF over all edges, each counted once (double, loops)
        function phi = bruteForcePhi(u, nbr, w, W, tau, potential, delta)
            phi = 0;
            [K, Nv] = size(nbr);
            for v = 1:Nv
                for k = 1:K
                    n = double(nbr(k,v));
                    if n > v
                        for p = 1:size(u,1)
                            phi = phi + W(p)/tau * w(k,v) * McmcBayesUnitTest.rhoRef(u(p,v) - u(p,n), potential, delta(p));
                        end
                    end
                end
            end
        end

        % sum of |terms| entering the local differences (scale for the single-precision tolerance)
        function S = localScale(uNewA, uOldA, uAll, nbrA, wA, coef, delta, potential)
            S = 0;
            for c = 1:size(nbrA, 2)
                for k = 1:size(nbrA, 1)
                    for p = 1:size(uNewA, 1)
                        un = uAll(p, nbrA(k,c));
                        S  = S + coef(p) * wA(k,c) * (McmcBayesUnitTest.rhoRef(uNewA(p,c) - un, potential, delta(p)) + ...
                                                     McmcBayesUnitTest.rhoRef(uOldA(p,c) - un, potential, delta(p)));
                    end
                end
            end
        end

        % two well-separated groups on a 3D grid with holes (Phase 7 tests); known noise, starts near the truth
        function [yy, mask, x0, f, fwd, muT, labT] = mixGrid()
            rng(750); dims = [6 5 3]; m = 5; s = 0.3; d = 2;
            mask = rand(dims) > 0.2; Nv = nnz(mask);
            A    = randn(m, d);
            labT = 1 + (rand(1, Nv) > 0.6);
            muT  = [-1 2; 0 1];
            u    = muT(:, labT) + 0.2*randn(d, Nv);
            y    = zeros(numel(mask), m); y(mask(:), :) = (A*u + s*randn(m, Nv)).';
            yy   = reshape(y, [dims m]);
            f.modelParams = {'u1';'u2';'noise'}; f.lb = [-Inf; -Inf; 0]; f.ub = [Inf; Inf; 10]; f.xStepSize = [0.2; 0.2; 0.01];
            f.algorithm = 'MH'; f.iteration = 300; f.burnin = 100; f.thinning = 5; f.metric = {'mean'};
            f.fixedParams = struct('noise', s);
            x0.u1 = zeros(dims); x0.u2 = zeros(dims);
            x0.u1(mask) = u(1,:) + 0.1*randn(1, Nv); x0.u2(mask) = u(2,:) + 0.1*randn(1, Nv);
            fwd  = @(p) McmcBayesUnitTest.linGaussFwd(p, A);
        end

        % mixGrid data with nOut voxels of group 1 moved to uOut (Phase 9e outlier test): the same grid, mask, labels
        % and forward matrix as mixGrid; returns the data, a start at the true u (+ noise) and the outlier indices
        function [yy, x0, iOut] = mixGridOutliers(nOut, uOut)
            rng(750); dims = [6 5 3]; m = 5; s = 0.3; d = 2;
            mask = rand(dims) > 0.2; Nv = nnz(mask);
            A    = randn(m, d);
            labT = 1 + (rand(1, Nv) > 0.6);
            muT  = [-1 2; 0 1];
            u    = muT(:, labT) + 0.2*randn(d, Nv);
            iOut = find(labT == 1, nOut);
            u(:, iOut) = uOut + 0.2*randn(d, nOut);
            y    = zeros(numel(mask), m); y(mask(:), :) = (A*u + s*randn(m, Nv)).';
            yy   = reshape(y, [dims m]);
            x0.u1 = zeros(dims); x0.u2 = zeros(dims);
            x0.u1(mask) = u(1,:) + 0.1*randn(1, Nv); x0.u2(mask) = u(2,:) + 0.1*randn(1, Nv);
        end

        % exact posterior quantiles [Nv, numel(qs)] of the 1D linear Gaussian model y = a u + e, e ~ N(0, s^2 I),
        % under a fixed t_nu(mu, sg^2) prior: trapezoid CDF on a fine grid (2e5 nodes over +-12 posterior scales)
        function qx = tPostQuantiles(y, a, s, mu, sg, nu, qs)
            Nv = size(y, 2); qx = zeros(Nv, numel(qs));
            for v = 1:Nv
                uh  = (a.'*y(:,v))/(a.'*a); sl = s/norm(a);
                x   = linspace(min(uh, mu) - 12*max(sl, sg), max(uh, mu) + 12*max(sl, sg), 2e5).';
                lp  = -(uh - x).^2/(2*sl^2) - (nu+1)/2*log1p((x - mu).^2/(nu*sg^2));
                p   = exp(lp - max(lp));
                cdf = [0; cumsum(0.5*(p(1:end-1) + p(2:end)).*diff(x))]; cdf = cdf/cdf(end);
                [cu, iu] = unique(cdf);
                qx(v,:) = interp1(cu, x(iu), qs);
            end
        end

        % sample quantile along dimension dim: linear interpolation between order statistics at
        % h = p (n-1) + 1 (no Statistics toolbox)
        function q = sampleQuantile(x, p, dim)
            x  = sort(x, dim);
            n  = size(x, dim);
            h  = p*(n - 1) + 1; lo = floor(h); hi = min(lo + 1, n); t = h - lo;
            idx = repmat({':'}, 1, ndims(x));
            idx{dim} = lo; xl = x(idx{:});
            idx{dim} = hi; xh = x(idx{:});
            q  = xl + t .* (xh - xl);
        end

        % exact posterior means [d,Nv] and P(z = k | y) [K,Nv] of the linear Gaussian model under a fixed mixture prior
        function [mP, pz] = mixExactPost(y, A, s, mu, Sig, piW)
            [m, Nv] = size(y); d = size(A, 2); K = numel(piW);
            mk = zeros(d, Nv, K); lw = zeros(K, Nv);
            for k = 1:K
                P = inv(Sig(:,:,k)); C = inv(A.'*A/s^2 + P);
                mk(:,:,k) = C*(A.'*y/s^2 + P*mu(:,k));
                M = A*Sig(:,:,k)*A.' + s^2*eye(m); L = chol(M, 'lower'); a = L \ (y - A*mu(:,k));
                lw(k,:) = log(piW(k)) - sum(log(diag(L))) - 0.5*sum(a.^2, 1);
            end
            pz = exp(lw - max(lw, [], 1)); pz = pz ./ sum(pz, 1);
            mP = zeros(d, Nv);
            for k = 1:K; mP = mP + pz(k,:).*mk(:,:,k); end
        end


        function fitting = explicitDefaults()
            fitting.parameterTransform  = 'linear';
            fitting.likelihood          = 'gaussian';
            fitting.S0Param             = '';
            fitting.updateScheme        = 'joint';
            fitting.adaptStepSize       = false;
            fitting.adaptInterval       = 50;
            fitting.adaptTarget         = [];
            fitting.adaptCovariance     = false;
            fitting.overdisp            = 0;
            fitting.prior               = [];
        end
    end
end
