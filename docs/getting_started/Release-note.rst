.. _gettingstarted-releasenote:

Release note
============

Development version (dev1.2, unreleased)
----------------------------------------

Bayesian priors for MCMC (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
* New experimental subclass ``mcmc_bayes`` (``utils/mcmc_bayes.m``) with marginal likelihoods (noise, and optionally the signal amplitude, integrated out), a hierarchical population prior ("BSP", with an optional ``K``-group mixture) and a spatial MRF prior fitted by two-stage empirical Bayes, after Spinner et al. 2021. See :ref:`mcmc-bayes`, :ref:`tutorial-mcmc_bayes_tutorial` and :ref:`api-mcmc_bayes-optimisation`.
* Every model class with MCMC support accepts ``fitting.mcmcClass = 'mcmc_bayes'`` (default ``'mcmc'``, unchanged behaviour). Priors that couple voxels need the whole volume in one GPU call; ``estimate()`` stops with ``<Class>:singleSegment`` otherwise.
* New in vivo demos ``demo_<class>_invivo_bayes.m`` for R2star, JointR1R2star, GREMWI, AxCaliberSMT, NEXI, SANDI and mcmicro.
* Two Rician noise models for ``mcmc_bayes``: ``fitting.likelihood = 'rician'`` (exact Rician density, for single magnitude measurements) and ``'gaussian_ricianmean'`` (Gaussian around the Rician mean, for averaged magnitudes such as spherical means; option ``fitting.ricianNav``). The noise is sampled, or known: a scalar ``fitting.ricianSigma`` or a noise map ``extraData.noiseSigma`` (passed through every model class with MCMC support, given in input-data units and normalised by the class like the data, e.g. by the b = 0 signal of the diffusion models, and sliced per GPU partition); with ``'rician'`` a known noise is fixed, not sampled. See the new section "Choosing the likelihood" in :ref:`mcmc-bayes`.
* Student-t population prior for ``mcmc_bayes``: ``fitting.prior.hierarchical.distribution = 't'`` with ``.nu`` degrees of freedom (default 4), for tissue with a small atypical sub-population (``K = 1`` only; both hyperpriors, fixed mode and the two-stage MRF). ``out.hyper.lambda`` maps the posterior mean of each voxel's scale weight (small = treated as an outlier). See "Student-t prior" in :ref:`mcmc-bayes`.
* Segmentation labels for ``mcmc_bayes``: ``fitting.prior.hierarchical.labels`` (or ``extraData.priorLabels`` through every model class with MCMC support, sliced per GPU partition) gives each label value inside the mask, label 0 included, its own Normal population prior, learned from its voxels only or fixed per group (e.g. a tract-specific prior for the corticospinal tract inside white matter); works with both hyperpriors and the two-stage MRF. ``out.hyper.labels`` maps the groups to the label values. See "Segmentation labels" in :ref:`mcmc-bayes`.
* Segmentation labels with the Student-t prior: ``prior.hierarchical.labels`` (or ``extraData.priorLabels``) together with ``distribution = 't'`` gives every label group its own Student-t population (one ``nu``), so that a voxel atypical for its own group (e.g. an unlabelled lesion inside a labelled tract) is not pulled to the group centre; ``out.hyper.lambda`` flags such voxels. Free and fixed mode, both hyperpriors and the two-stage MRF. Existing configurations give bitwise-identical output. See "Labels with the Student-t prior" in :ref:`mcmc-bayes`.
* ``run_two_stage`` checks the convergence of the stage-1 population prior before fixing it: if the largest R-hat of ``mu`` (and ``pi`` of a mixture) exceeds ``prior.hierarchical.stage1RhatMax`` (default 1.1), it stops with ``mcmc_bayes:stage1NotConverged`` (``Inf`` disables the check; with one chain a warning ``mcmc_bayes:stage1NoRhat``). Two-stage runs with converged stage 1 are unchanged.
* The model classes pass the per-voxel ``mcmc_bayes`` inputs (``extraData.noiseSigma``, ``extraData.priorLabels``) through one set of helpers: ``mcmc_bayes.take_voxel_maps``, ``voxel_maps_to_fitting`` and ``slice_voxel_maps`` (the noise-map helpers of 9a remain and behave as before).
* ``DWIutility.compute_rotationally_invariant_signal`` and the ``prepare_dwi_data`` methods of the diffusion classes return the per-voxel normalisation map as an extra (optional) output.
* ``gpuR2starMapping.estimate`` accepts an optional 4th argument ``extraData`` (for ``extraData.noiseSigma``); the 3-argument call is unchanged.

askAdam solver
^^^^^^^^^^^^^^
* **Bug fix:** spatial TV (``fitting.lambda`` > 0) failed for the classes whose default ``regmap`` is a single name (``gpuGREMWI``, ``gpuMCRMWI``: ``'MWF'``; ``gpuAxCaliberSMT``: ``'a'``; ``gpuNEXI``: ``'fa'``; ``gpuMEAxCaliberSMT``: ``'r'``) unless ``regmap`` was given as a cell; a single name is now accepted.
* **Behaviour change:** every model class sets its own ``fitting.initialLearnRate`` and ``fitting.decayRate`` for askAdam, chosen in a per-model study (fastest setting within 3% of each model's best error, robust to the start); e.g. NODDI 0.03 / 0 (2.6x faster), DKI 0.01 / 2e-3 (2.2x faster), NEXI 1e-3 / 2e-3 (9% lower error); GREMWI keeps 1e-3 / 0. The generic askAdam default is unchanged (1e-3 / 0); set these two fields to reproduce earlier results. See :ref:`askadam-learning-rate`.
* New opt-in ``fitting.parameterTransform = 'sine'``: :math:`\theta = \text{lb} + (\text{ub}-\text{lb})(\sin z + 1)/2` (MINUIT-style), smooth like ``'sigmoid'`` but approaching a bound much faster; the default ``'sigmoid'`` is unchanged (bitwise-identical output). :ref:`askadam-parameter-transform` now compares the three transforms (strengths, weaknesses, a benchmark).
* ``gpuMEAxCaliberSMT`` (experimental) defaults to ``fitting.parameterTransform = 'sine'`` with askAdam (lowest error in the per-model benchmark, :ref:`askadam-parameter-transform`); set ``'sigmoid'`` for earlier results.
* **Behaviour change:** ``gpuR2starMapping`` and ``gpuJointR1R2starMapping`` (and the new ``gpuDTI``, ``gpuDKI``) default to ``fitting.parameterTransform = 'linear'`` with askAdam. In a benchmark of every model class, these models reached the same accuracy with ``'linear'`` as with ``'sigmoid'`` at convergence, and converged much faster (R2*: median error 0.013 vs 0.187 of the parameter range at 300 iterations). Set ``fitting.parameterTransform = 'sigmoid'`` to reproduce earlier results. The multi-compartment models keep ``'sigmoid'``, which gave the lowest error there (:ref:`askadam-parameter-transform`).
* New optimiser ``fitting.optimiser = 'lbfgs'`` (MATLAB ``lbfgsupdate``; options ``lbfgsHistorySize``, ``lbfgsLineSearchMethod``, ``lbfgsMaxNumLineSearchIterations``, ``lbfgsInitialInverseHessianFactor``, default ``'auto'`` = 1/norm of the first gradient). All voxels share one line search and one curvature history; use it with the L2 loss and ``fitting.convergenceStepTol = 0``. It works on simple models (R2\*) but not on models whose parameters differ in sensitivity by orders of magnitude (e.g. MCR-MWI); Adam remains the default.
* New opt-in option ``fitting.adamupdateEpsilonScaling = 'voxel'`` (default ``'none'``, unchanged behaviour): the Adam epsilon is divided by the number of voxels in the fit or memory partition. The loss is a mean over voxels, so each voxel's gradient scales with 1/Nvox; with a fixed epsilon, weakly determined parameters stop moving earlier in larger volumes and results depend on the volume size and partitioning. See :ref:`askadam-convergence-epsilon`.

MCMC solver
^^^^^^^^^^^
* New opt-in options of the Metropolis-Hastings sampler: ``parameterTransform``, ``updateScheme``, ``adaptStepSize``, ``adaptCovariance`` (adaptive Metropolis) and ``overdisp``, with R-hat and ESS in ``out.diagnostics``. All off by default (output unchanged). See :ref:`mcmc-sampler-options`.
* The affine-invariant ensemble sampler supports ``parameterTransform``. ``'ensemble'`` is the algorithm name; ``'GW'`` remains accepted as a legacy label, also in the forward models of R2star, JointR1R2star and GREMWI.
* ``mcmc`` checks that the forward model returns ``[Nmeas, Nvoxel]`` (error ``mcmc:forwardSize``).
* ``gpuMCRMWI`` supports ``fitting.solver = 'mcmc'`` (Metropolis-Hastings) and ``fitting.mcmcClass = 'mcmc_bayes'`` (experimental). On complex data the per-flip-angle background-frequency offset is sampled as ``dfreqBKG1..N`` and returned as ``dfreqBKG`` ``[x,y,z,Nfa]`` in the metric maps. The chains mix poorly for this model (many coupled parameters): check ``out.diagnostics.rhat``.

Model options
^^^^^^^^^^^^^
* New opt-in fitting.noiseModel = 'ricianmean' of gpuNEXI (askadam and mcmc, lmax = 0): the forward model returns the Rician mean of the spherical-mean signal, with the noise SD in extradata.noiseSigma; the 'likelihood' starting points use the same noise floor. Default fits are unchanged (bitwise). Helper utils.rician_mean_smooth (differentiable Rician mean).
* gpuNEXI returns the exchange time tex = (1 − fa)/ra [ms] with every estimate (MCMC: from the posterior samples).
* **Bug fix:** the clinical ``gpuSANDI`` model (``fitting.model = 'clinical'``) failed with ``fitting.solver = 'mcmc'`` (the fixed ``Da`` did not broadcast in the MCMC forward model); test added.
* **Bug fix:** ``gpuGREMWI`` detects real-valued (magnitude) input again and sets ``fitting.isComplex = false`` automatically (``check_set_default`` set the field on its input instead of its output, so magnitude data were fitted with the complex model unless ``isComplex = false`` was given).
* **Behaviour change:** ``gpuMCRMWI`` askadam defaults ``fitting.tol = 1e-4`` and ``fitting.convergenceValue = 1e-5``. askadam's generic absolute loss threshold (``tol = 1e-3``) is above the weighted, normalised loss of in vivo data and stopped the fit after about 250 iterations with MWF still at its uniform starting value (flat MWF maps); the new values are those validated for in vivo MCR-MWI fits. Set ``tol = 1e-3`` and ``convergenceValue = 1e-6`` to reproduce earlier results.
* New opt-in ``fitting.model = 'clinical'`` of ``gpuSANDI`` (clinical SANDI, Lee et al. 2026): ``Rs`` (1–12 µm), ``fs`` and ``f`` are fitted, ``Da`` is fixed (``fitting.clinicalDa``, 1.85 µm²/ms) and ``De`` is tied to the volume fractions (``fitting.clinicalD0``, 3 µm²/ms); derived maps ``fneurite``, ``fextra``, ``De``, ``Da``. The default ``'standard'`` model is unchanged. See :ref:`supportedmodels-SANDI`.
* **Bug fix (changes default starting points):** the ``'likelihood'`` start of ``gpuSANDI`` dropped the ``Da`` row of its simulated parameters instead of the extra one, so ``Da`` started from ``De`` values and ``De`` from a non-SANDI value. Fits with ``fitting.start = 'likelihood'`` (the default) now start from the correct values and can differ from earlier results.
* **Behaviour change (fits with** ``lmax = 2`` **only):** the weights of the rotational invariants in ``gpuNEXI``, ``gpuSANDI``, ``gpuAxCaliberSMT``, ``gpuMEAxCaliberSMT``, ``gpumcmicro`` (and the starting-point dictionaries) are now proportional to (2l+1)·N per shell instead of N/(2l+1): at high SNR the variance of the invariant :math:`S_l` is σ²/((2l+1)N), so the l = 2 invariant was under-weighted 25-fold relative to l = 0. ``lmax = 0`` fits are unchanged. ``gpuNODDI`` (rotational invariants) already used inverse-variance weights.
* **Behaviour change:** ``gpuIVIM``, ``gpuDTI``, ``gpuDKI`` and ``gpuNODDI`` return ``S0`` in data units (the fitted relative ``S0`` times ``out.signalScale``, for every point estimate and the MCMC posterior samples; ``out.S0Units = 'data'``), as ``gpuMCRMWI`` and ``gpuGREMWI`` already did. Code that multiplied ``S0`` by ``out.signalScale`` must not do it again (check ``out.S0Units``).
* ``gpuMCRMWI`` has two opt-in priors for the askAdam solver, both off by default (output unchanged). ``fitting.HCFMprior`` adds a Gaussian prior that pulls ``freqMW`` and ``freqIW`` towards the hollow-cylinder fibre model prediction at the current g-ratio. It is either orientation-averaged (no extra input) or uses measured fibre orientations (``extraData.theta``/``.ff``, as for DIMWI). Its width follows from the uncertainty of the myelin susceptibilities and of E (Wharton & Bowtell 2012). ``fitting.R2sEWgeIW`` adds a one-sided penalty enforcing R2*EW ≥ R2*IW, against swapped intra-/extra-axonal pools. See :ref:`supportedmodels-MCRMWI-priors`, including the in vivo results: MWF slightly more repeatable, but IWF less.
* ``gpuMCRMWI``: opt-in Gaussian prior ``fitting.GaussianPrior`` (askAdam only, off by default) on chosen parameters (default R2*MW and k). Centres either data-driven (``mode = 'data'``: ``estimate`` fits without the prior first and uses the median and robust SD of that fit, per label of ``extraData.priorLabels`` if given; ``out.GaussianPrior``, ``out.firstPass``) or user-given (``mode = 'user'``: scalars or maps; defaults R2*MW 100 ± 17 s\ :sup:`-1`, k 2 ± 1 s\ :sup:`-1`). See :ref:`supportedmodels-MCRMWI-priors`.

New models
^^^^^^^^^^
* ``gpuSANDIX`` and ``gpuESANDIX`` (folder ``SANDIX``): SANDI with neurite exchange, and with an additional impermeable-neurite population (Olesen et al. 2022; :ref:`supportedmodels-sandix`, :ref:`supportedmodels-esandix`). Narrow-pulse Kärger exchange (as ``gpuNEXI``) and a finite-pulse soma; l = 0 and 2; askadam, mcmc, mcmc_bayes; ``fitting.noiseModel = 'ricianmean'``; derived exchange time ``tex``. Noise-propagation demos and phantom (``tests/validation/sandix/sandix_phantom.m``).
* ``gpuIVIM``: bi-exponential intravoxel incoherent motion model (:ref:`supportedmodels-ivim`); bounds D ≤ 3.5 and D* ≤ 100 µm²/ms, and D* ≥ 3 µm²/ms by default with MCMC; benchmarked on the OSIPI TF2.4 brain phantom against OSIPI's consensus and two other fits; in vivo demo on the OSIPI brain data (``IVIM/demo_gpuIVIM_invivo.m``, ``utils/check_ivim_invivo_demo_data.m``).
* ``gpuDTI``: diffusion tensor model fitted to the signal (askadam, MH, ensemble, ``mcmc_bayes``), so real-valued data with negative values can be used; parametrisation by the 6 tensor elements or by MD and 5 deviatoric terms (``fitting.tensorParam = 'MDdeviatoric'``, for a population prior on MD); tensor metrics in ``out.<estimate>.derived`` (e.g. ``out.final.derived``), with the three eigenvectors V1-V3; in vivo demo ``DTI/demo_gpuDTI_invivo.m`` (:ref:`supportedmodels-dti`). ``gpuDTI`` and ``gpuDKI`` default to ``fitting.tol = 0`` and ``convergenceGradTol = 0`` (askadam's absolute thresholds are above the normalised L2 loss at high SNR).
* ``gpuDTI``: opt-in free-water elimination (``fitting.freeWater``; Hoy et al. 2014): an isotropic compartment with the fixed diffusivity ``fitting.Diso`` (3.0 µm²/ms) and the fraction ``fw``, tissue tensor metrics, grid-search start; voxels with a single-tensor MD above ``fitting.mdreg`` (2.7 µm²/ms) are set to pure free water. Validated against DIPY ``FreeWaterTensorModel`` (:ref:`dti-free-water`).
* ``gpuDKI``: diffusion kurtosis model fitted to the signal (askadam, MH, ensemble, ``mcmc_bayes``), 6 diffusion and 15 kurtosis tensor elements; MK, AK, RK and the DTI metrics in ``out.<estimate>.derived``; with askadam, an opt-in constraint (:math:`D_{app} \geq 0`, :math:`0 \leq K_{app} \leq 3/(b_{max} D_{app})`, ``fitting.constraint``) and an opt-in joint TV of the kurtosis tensor (``fitting.TVtype = 'joint'``) and an opt-in noise-normalised TV ``lambda`` (``fitting.TVnormalise``) against black voxels in the kurtosis maps; in vivo demo ``DKI/demo_gpuDKI_invivo.m`` (:ref:`supportedmodels-dki`).
* ``gpuNODDI``: NODDI with a Watson distribution, fitted to the full signal (with the fibre direction) or, with ``fitting.signalType = 'rotinv'``, to the rotational invariants of order 0 and 2 of each shell; validated against the UCL NODDI toolbox; the grid-search start of the 'full' fit uses the rotational invariants (``fitting.priorGrid``, about 9 times faster, same result); in vivo demo ``NODDI/demo_gpuNODDI_invivo.m`` (:ref:`supportedmodels-noddi`).
* ``gpuMAPMRI``: mean apparent propagator MRI (Özarslan et al. 2013) with the Laplacian regulariser (Fick et al. 2016; weight fixed or by generalised cross-validation), anisotropic and isotropic bases; solvers askadam, mcmc, closed-form least squares (``'lsq'``) and exact positivity (``'admm'``); RTOP, RTAP, RTPP, MSD, QIV and non-Gaussianity; translated from DIPY (BSD) and validated against it to floating-point precision (:ref:`supportedmodels-mapmri`).
* ``gpuMEAxCaliberSMT`` (experimental) moved from ``AxCaliberSMT/sandbox/`` to ``AxCaliberSMT/``: multi-echo AxCaliberSMT, now on the path via ``addpath_gacelle`` (:ref:`supportedmodels-meaxcalibersmt`).

Fixes
^^^^^
* A user-defined numeric ``fitting.start`` was overwritten by the default start points in ``gpuMCRMWI``, ``gpuGREMWI``, ``gpuJointR1R2starMapping``, ``gpumcmicro``, ``gpuNEXI``, ``gpuSANDI`` (and sandbox ``gpuSANDIX``, ``gpuStick``); it is now used.
* ``gpuMCRMWI`` with ``fitting.isFitExchange = false``: the non-exchange T1 model received the flip angles on the wrong array dimension. With complex data this either failed (per-flip-angle inputs such as ``extraData.pini`` ``[x,y,z,1,Nfa]`` or a per-flip-angle field map: output of the wrong size) or, with single maps, ran but compared each measurement with the model of another flip angle or of the other real/imaginary part. Complex-data fits without exchange made with earlier versions should be redone; magnitude-data fits are unaffected (identical output).
* ``gpuMCRMWI``: the eigenvalue discriminant of the exchange model is clamped at 0, so single-precision round-off near ``k = 0`` no longer makes ``sqrt`` fail on the GPU (other values unchanged).
* ``gpuAxCaliberSMT``, ``gpuNEXI``: default MCMC noise lower bound lowered from 0.01 to 0.001 (the old bound could bind at high SNR and widen the posterior).
* ``gpumcTFI``: ``fitting.start`` now defaults to ``'prior'``, and ``extraData.fint`` is optional as documented.
* ``utils/rician.m``: ``rician_mean_gacelle`` and ``L12_gacelle`` use exponentially scaled Bessel functions and no longer clamp the argument, so the Rician mean keeps its bias correction above an SNR of about 18 (the old code returned the signal itself there) and has no overflow at any SNR. They still work with ``dlarray``. ``rician_mean`` no longer errors (it called ``this.L12`` in a static method).

v1.1
----

Release date: 9 September 2026 (`GitHub release <https://github.com/kschan0214/gacelle/releases/tag/v1.1>`__)

Full diff since v1.0: `v1.0...v1.1 <https://github.com/kschan0214/gacelle/compare/v1.0...v1.1>`_.

New QSM module
^^^^^^^^^^^^^^
* New ``qsm/`` module, added as a new category of model class alongside the existing microstructure/relaxometry ones:

  * ``gpumcTFI`` - multi-echo complex Total Field Inversion: jointly reconstructs a preconditioned susceptibility map, R2*, M0 and a phase offset directly from raw complex multi-echo GRE data in a single nonlinear fit, combining mono-exponential R2* decay with the dipole-convolved local field's phase evolution across echoes (see :ref:`supportedmodels-mcTFI`). Spatial regularisation follows the MEDI family (anatomically-weighted TV, optional automatic CSF zero-referencing), implemented via a new internal ``+MEDI_helper`` package.
  * ``gpuPDF`` - GPU implementation of Projection onto Dipole Fields background field removal for QSM/phase processing (see :ref:`supportedmodels-PDF`).
* ``R2starMapping`` (single-compartment mono-exponential R2* decay) is now documented and packaged as its own standalone model rather than only as a component of the joint VFA-R1/R2* fit (see :ref:`supportedmodels-R2starMapping`); its implementation was also rewritten alongside the other model classes described below.

Unified solver architecture
^^^^^^^^^^^^^^^^^^^^^^^^^^^
* Every model class now exposes a single ``fitting.solver = 'askadam' | 'mcmc'`` option and one ``estimate(...)`` entry point, replacing the previous pattern of separate ``gpu<Model>`` / ``gpu<Model>mcmc`` classes per solver (e.g. ``gpuNEXI`` + ``gpuNEXImcmc``, ``gpuJointR1R2starMapping`` + ``gpuJointR1R2starMappingmcmc``, ``gpuAxCaliberSMT`` + ``gpuAxCaliberSMTmcmc`` are each now a single class). The old solver-specific classes have been removed from the main model folders (old implementations kept only under each model's ``sandbox/deprecated/`` for reference). ``gpuMEAxCaliberSMT`` and ``gpuNEXIrice`` remain experimental and live under their model's ``sandbox/`` rather than being part of this release's supported model set.
* All demo/example scripts across every model were updated and re-validated against the new interface.
* **Breaking:** ``gpuSANDI`` and ``gpumcmicro``'s ``estimate()`` now take arguments in the same ``(data, mask, extraData, fitting, pars0)`` order as every other model class. Both previously took ``(data, mask, fitting, extraData, pars0)`` - ``fitting`` before ``extraData`` - which was the odd one out and easy to get wrong when adapting a script from another model's page. Update any existing calls to these two models' ``estimate()`` accordingly.

Automatic GPU memory management
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
* New automatic memory manager (``utils.find_optimal_segment_3D``), enabled via ``fitting.autoMemManage = 1``: probes peak GPU memory on small sub-samples of the data, predicts the peak memory a full-volume fit would need, and - only if that would exceed available VRAM - transparently partitions the volume into density-balanced, halo-padded chunks that are fitted sequentially and reassembled. Works with both ``askadam.m`` and ``mcmc.m``. See :ref:`automatic_memory_management`.
* Manual override of partitioning via ``fitting.segmentOverlap`` (halo size) and ``fitting.NSegmentUser`` (force a minimum partition count).

askAdam solver improvements
^^^^^^^^^^^^^^^^^^^^^^^^^^^
* ``askadam.m`` was substantially reorganised and extended (see :ref:`askadam-convergence`):

  * Five independent stopping criteria instead of a single loss threshold: loss threshold, loss convergence (selectable ``fitting.convergenceModel``: ``'linear'`` slope or ``'ema'``), step-norm convergence, gradient-norm convergence, and max iterations, each with its own patience window.
  * New ``fitting.robustConvergence`` option for outlier-robust convergence detection, so a minority of poorly-fitting voxels is less likely to stall or prematurely trigger convergence for the whole volume.
* New default parameter-space transform, ``fitting.parameterTransform = 'sigmoid'`` (unconstrained logit/sigmoid reparameterisation), replacing the previous hard-clamped linear rescaling as the default. This fixes a boundary-sticking failure mode where Adam's adaptive step size could numerically freeze a parameter near its bound even when the true optimum was well inside the feasible region. The old behaviour is still available via ``fitting.parameterTransform = 'linear'``. See :ref:`askadam-parameter-transform`.

MCMC solver improvements
^^^^^^^^^^^^^^^^^^^^^^^^
* ``mcmc.m`` substantially reworked alongside the memory-manager and unified-solver changes above.
* New fixed-anchor-walkers option for the affine-invariant ensemble sampler.

Toolbox / convenience
^^^^^^^^^^^^^^^^^^^^^
* New ``addpath_gacelle.m`` - adds the whole toolbox to the MATLAB path in one call, automatically excluding ``docs/``, ``sandbox/``, ``deprecated/`` and ``mpl_training/`` folders.
* New ``utils.GACELLE_version`` helper reporting the installed toolbox version.
* New ``utils.check_dwi_invivo_demo_data`` / ``utils.check_gre_invivo_demo_data`` helpers used by the in-vivo demo scripts to check for (and prompt download of) the required example data.

Documentation
^^^^^^^^^^^^^
* New "Advanced" section: :ref:`automatic_memory_management`, :ref:`askadam-convergence`, :ref:`askadam-parameter-transform`.
* New :doc:`Writing a new model <../tutorial/writing_a_new_model>` tutorial, walking through the shared model-class skeleton using ``gpuR2starMapping`` as a worked example.
* New :doc:`Understanding the output <output_handling>` page describing the ``out`` structure returned by ``askadam.m`` and ``mcmc.m``.
* New reference pages for :ref:`supportedmodels-mcTFI`, :ref:`supportedmodels-PDF`, :ref:`supportedmodels-R2starMapping`, :ref:`supportedmodels-mcmicro` and :ref:`supportedmodels-SANDI`.

v1.0
----

Release date: 16 November 2025 (`GitHub release <https://github.com/kschan0214/gacelle/releases/tag/v1.0>`__)

Initial tagged release.
