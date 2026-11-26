.. _supportedmodels-dti:

gpuDTI
======

gpuDTI fits the diffusion tensor model to diffusion MRI by non-linear least squares on the signal itself, not on its logarithm:

.. math::

    S(b, \mathbf{g}) = S_0 \, e^{-b\, \mathbf{g}^T \mathbf{D}\, \mathbf{g}}

with the symmetric diffusion tensor :math:`\mathbf{D}` (6 unique elements). b-values are in ms/µm² (1000 s/mm² = 1 ms/µm²), as in GACELLE's other diffusion models, so the tensor elements are in µm²/ms. The b-vectors are in the image (voxel-axis) frame of the data, as FSL bvecs, and the tensor is in the same frame.

Because the fit uses the signal, it accepts **real-valued data with negative values** (for example phase-corrected real DWI, or signal nulled by an inversion pulse): askadam's L2 loss and the MCMC Gaussian likelihood use each measurement as it is. A log-linear fit (e.g. MRtrix ``dwi2tensor``, FSL ``dtifit``) cannot use non-positive values and is biased at low SNR, where :math:`E[\log S] < \log E[S]`. With magnitude data at low SNR the Rician noise floor is not modelled by the default Gaussian likelihood; use ``mcmc_bayes`` with ``likelihood = 'rician'`` for that.

Reference: `Basser, P.J., Mattiello, J., LeBihan, D., 1994. MR diffusion tensor spectroscopy and imaging. Biophys J 66, 259-267. <https://doi.org/10.1016/S0006-3495(94)80775-1>`_

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - diffusion, one diffusion time, b ≤ 1 ms/µm² ``[x,y,z,Nvol]``
   * - Fitted parameters
     - ``S0`` (data units), six tensor elements (µm²/ms); with free-water elimination also ``fw``
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.003, ``decayRate`` 0, ``parameterTransform`` ``'linear'``, loss ``'L1'``, start ``'prior'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``DTI/demo_gpuDTI_invivo.m``, ``DTI/demo_noise_propagation.m``

Usage
^^^^^
.. code-block::

    obj = gpuDTI(b, bvec);
    [out] = obj.estimate( data, mask, extraData, fitting, pars0);

Model parameters
^^^^^^^^^^^^^^^^
.. literalinclude:: ../../DTI/gpuDTI.m
    :language: matlab
    :lines: 7-14,25-29

Two parametrisations, chosen with ``fitting.tensorParam``:

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - fitting.tensorParam
     - Parameters (then ``noise`` for mcmc)
   * - 'elements' (default)
     - S0, Dxx, Dyy, Dzz, Dxy, Dxz, Dyz
   * - 'MDdeviatoric'
     - S0, MD, dDxx, dDyy, Dxy, Dxz, Dyz, with MD = trace/3, dDxx = Dxx - MD, dDyy = Dyy - MD (Dzz = MD - dDxx - dDyy)

Both describe the same tensor and give the same signal. ``'MDdeviatoric'`` makes MD a parameter, so that ``mcmc_bayes`` can put a population prior on MD alone (``prior.hierarchical.params = {'MD'}``), e.g. when the anisotropy is poorly determined.

Positive definiteness is not enforced: the bounds keep the diagonal elements non-negative only. Voxels whose fitted tensor has a negative eigenvalue are flagged in ``out.<estimate>.derived.nonPSD`` (e.g. ``out.final.derived.nonPSD``).

Bounds, default start and MCMC step of each parameter (amplitude parameters relative to the data scale):

.. include:: ../_generated/params_gpuDTI.rst

Options
^^^^^^^
``obj = gpuDTI(b, bvec);``

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Input
     - Description
   * - b
     - b-value of each volume of 'data', same order [ms/um2]; b = 0 volume(s) are needed
   * - bvec
     - gradient directions [3,Nb] (or [Nb,3]) in the image frame of 'data'; at least 6 non-collinear directions

``[out] = obj.estimate( data, mask, extraData, fitting, pars0);``

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Input
     - Description
   * - data
     - 4D DWI, [x,y,z,dwi], one volume per entry of b; real-valued (magnitude, or phase-corrected real, may be negative)
   * - mask
     - 3D mask, [x,y,z]
   * - extraData
     - Not used, kept for the common interface ([] is fine); ``.noiseSigma`` / ``.priorLabels`` for ``mcmc_bayes``
   * - fitting
     - Structure array for model parameter estimation (only class-specific options shown)
   * - fitting.solver
     - Solver used for estimation, 'askadam' (default) | 'mcmc'
   * - fitting.tensorParam
     - Tensor parametrisation, 'elements' (default) | 'MDdeviatoric'
   * - fitting.freeWater, fitting.Diso, fitting.mdreg
     - (optional) ``freeWater = true`` adds an isotropic free-water compartment with the fixed diffusivity ``Diso`` (default 3.0 µm²/ms) and the fraction ``fw``; the tensor is then that of the tissue. ``mdreg`` (default 2.7 µm²/ms, ``Inf`` to switch off): voxels whose single-tensor MD exceeds it are set to pure free water. Needs at least two b > 0 shells; see :ref:`dti-free-water`
   * - fitting.parameterTransform
     - askadam bound handling, 'linear' (default for this class) | 'sigmoid' | 'sine'; see :ref:`askadam-parameter-transform`
   * - fitting.start
     - Starting point method, 'prior' (default, weighted log-linear fit of the positive signal) | 'default' | 1xM parameters array
   * - pars0
     - Structure array of starting points, one field per model parameter, same spatial size as 'data' (Optional)

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Output
     - Description
   * - out.final / out.median, out.mean, ...
     - Parameter maps of the chosen parametrisation (askadam / mcmc)
   * - out.<estimate>.derived
     - Tensor metrics of each point estimate: ``out.final.derived`` and ``out.min.derived`` (askadam), ``out.mean.derived``, ``out.median.derived``, ``out.mode.derived`` (mcmc, those in ``fitting.metric``): MD, AD, RD [um2/ms], FA, V1, V2, V3 [x,y,z,3] (eigenvectors of L1, L2, L3), eigenvalues L [x,y,z,3], the 6 elements and nonPSD
   * - out.signalScale
     - Mean b = 0 signal used to normalise the data
   * - out.mask
     - Final signal mask

.. note::
   The data are normalised voxel-wise by the mean b = 0 signal before fitting; ``S0`` is returned in data units (the fitted relative ``S0`` times ``out.signalScale``; ``out.S0Units = 'data'``). Voxels whose mean b = 0 signal is below 1% of its 99th percentile (including negative b = 0 means in real-valued data) are removed from the mask; use ``out.mask`` in later analysis.

.. note::
   Low SNR. On a simulated phantom with real-valued Gaussian noise (485 volumes, b up to 1.6 ms/µm², MD 0.4-0.7 µm²/ms), a weighted log-linear fit underestimated MD by 10 / 30 / 55 % at a per-volume SNR at b = 0 of 8 / 4 / 2. gpuDTI starts from that fit; with the default askadam settings (at most 10000 iterations, default convergence tolerance) it stopped after about 1400 / 3100 iterations at SNR 4 / 2 with an MD bias of about -1 %. Capping the iterations much lower (e.g. ``fitting.iteration = 1000``) leaves the fit near the biased start at low SNR (-4 / -20 % at SNR 4 / 2). The MH posterior mode, median and mean were +3, +6 and +7 % at SNR 2 (the posterior of MD is right-skewed).

.. note::
   For mcmc, ``out.median.derived`` (and ``.mean``, ``.mode``) is computed from the posterior summary of the tensor parameters (e.g. the median of each element), not the posterior of each metric. FA, eigenvalues and V1 are non-linear functions of the tensor, so their posterior summaries can differ, especially at low SNR.

.. note::
   The start (``fitting.start = 'prior'``) is a weighted log-linear fit with weights :math:`S^2` (Salvador et al. 2005); non-positive measurements get weight 0. Voxels with fewer than 7 positive measurements keep the default start.

.. note::
   As with the other model classes, ``fit`` adapts the object's parameter list to the solver and to ``fitting.tensorParam``, so construct a new object for each fit with a different solver.

``estimate()`` runs the automatic GPU memory manager, which fits large volumes in partitions (:ref:`automatic_memory_management`).

More options:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.lossFunction``
     - ``'L1'``
     - askadam loss; ``'L2'`` for least squares
   * - ``fitting.tol``, ``fitting.convergenceGradTol``
     - 0, 0
     - absolute stopping thresholds switched off (they stop L2 fits at high SNR at the start)
   * - ``fitting.regmap``
     - ``{'S0'}``
     - map regularised by askadam TV when ``fitting.lambda`` > 0

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply; the class defaults are listed in :ref:`askadam-class-defaults`.

.. _dti-free-water:

Free-water elimination
^^^^^^^^^^^^^^^^^^^^^^
Partial volume with cerebrospinal fluid (near the ventricles, in the fornix, with atrophy or oedema) raises MD and lowers FA of a single-tensor fit. ``fitting.freeWater = true`` fits the two-compartment model of Hoy et al. (2014):

.. math::

   S = S_0 \left[(1 - f_w)\, e^{-b\, \mathbf{g}^T \mathbf{D}\, \mathbf{g}} + f_w\, e^{-b\, D_{iso}}\right]

with the tissue tensor :math:`\mathbf{D}`, the free-water fraction :math:`f_w` (``fw``, output ``out.<estimate>.fw``) and the fixed free-water diffusivity :math:`D_{iso}` (``fitting.Diso``, default 3.0 µm²/ms, water at 37 °C). FA, MD, AD, RD and V1-V3 in ``out.<estimate>.derived`` are then those of the tissue.

* **Acquisition**: at least two b > 0 shells; with one shell :math:`f_w` and the tissue MD cannot be separated (error ``gpuDTI:freeWaterShells``). Hoy et al. recommend a low and a high shell (about 0.5 and 1-1.5 ms/µm²).
* **Starting point** (``fitting.start = 'prior'``): the grid search of Hoy et al. For each :math:`f_w` on a grid (steps of 0.05, then 0.01 around the best), the water signal is removed, the tissue tensor is fitted by weighted log-linear least squares, and the :math:`f_w` with the smallest residual of the two-compartment signal is kept. askadam or MCMC then refines all parameters.
* **Pure free water** (``fitting.mdreg``): where the single-tensor MD exceeds ``mdreg`` (default 2.7 µm²/ms), the voxel is treated as free water: ``fw = 1``, the tissue tensor is 0, and ``out.<estimate>.derived.freeWaterOnly`` flags it, as in DIPY. There the model is degenerate, because an isotropic tissue tensor with an MD near :math:`D_{iso}` fits as well as :math:`f_w = 1`.
* **Mostly free water**: with :math:`f_w` above about 0.8, little tissue signal is left and the tissue tensor is poorly determined (it may be non-positive definite, ``derived.nonPSD``). Use the tissue metrics where :math:`f_w` is below about 0.7.

.. code-block:: matlab

    fitting                 = struct('solver', 'askadam', 'lossFunction', 'L2');
    fitting.freeWater       = true;                         % free-water elimination
    out = gpuDTI(b, bvec).estimate(data, mask, [], fitting);
    fw  = out.final.fw;                                     % free-water fraction
    FAt = out.final.derived.FA;                             % tissue FA

.. note::
   Validation against DIPY 1.8 ``FreeWaterTensorModel`` (Hoy et al.'s method, non-linear least squares), protocol of ds006181 (b = 0, 0.35 and 0.8 ms/µm², 106 volumes), askadam ``'L2'``:

   * Phantom (2000 voxels, :math:`f_w` 0-0.8, tissue MD 0.5-1.0 µm²/ms, FA 0.1-0.8, b = 0 SNR 30), bias / RMSE: :math:`f_w` -0.005 / 0.052 (DIPY -0.003 / 0.050); tissue FA +0.022 / 0.097 (DIPY +0.024 / 0.099); tissue MD +0.010 / 0.137 µm²/ms (DIPY +0.004 / 0.131). A single-tensor fit of the same data: FA -0.188 / 0.236, MD +0.62 / 0.76.
   * In vivo (5 slices, 20883 voxels): both flag the same 825 voxels as pure free water. In the 19704 voxels where both report a tissue tensor, :math:`f_w`, FA and MD agree to a median difference of about 1e-7 (95% of voxels within 6e-4): both reach the same least-squares solution. The remaining differences are in voxels with :math:`f_w` above about 0.85, where the tissue tensor is undetermined.

Reference: `Hoy, A.R., Koay, C.G., Kecskemeti, S.R., Alexander, A.L., 2014. Optimization of a free water elimination two-compartment model for diffusion tensor imaging. NeuroImage 103, 323-333. <https://doi.org/10.1016/j.neuroimage.2014.09.053>`_

In vivo example
^^^^^^^^^^^^^^^
A few slices of the public demo data fitted with the default settings, with MCMC (adaptive Metropolis-Hastings, 2 chains of 4×10\ :sup:`4` iterations) and with the option that matters most for this model. Script: ``tests/validation/model_figures/model_figure.m`` (``model_figure('DTI', outDir)``).

.. image:: ../_images/models/DTI_figure.png
   :width: 100%

.. include:: ../_generated/figure_notes/DTI.rst

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuDTI`` can be fitted with a hierarchical (population) prior and a spatial prior. With ``fitting.tensorParam = 'MDdeviatoric'`` the prior can be put on MD only. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

Examples
^^^^^^^^
Example script for noise propagation (real-valued data, SNR 10), compared with the log-linear start:

.. literalinclude:: ../../DTI/demo_noise_propagation.m
    :language: matlab

Example script for in vivo data (public demo data ds006181):

.. literalinclude:: ../../DTI/demo_gpuDTI_invivo.m
    :language: matlab
