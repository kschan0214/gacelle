.. _supportedmodels-dti:
.. role::  raw-html(raw)
    :format: html

gpuDTI
======

gpuDTI fits the diffusion tensor model to diffusion MRI by non-linear least squares on the signal itself, not on its logarithm:

.. math::

    S(b, \mathbf{g}) = S_0 \, e^{-b\, \mathbf{g}^T \mathbf{D}\, \mathbf{g}}

with the symmetric diffusion tensor :math:`\mathbf{D}` (6 unique elements). b-values are in ms/µm² (1000 s/mm² = 1 ms/µm²), as in GACELLE's other diffusion models, so the tensor elements are in µm²/ms. The b-vectors are in the image (voxel-axis) frame of the data, as FSL bvecs, and the tensor is in the same frame.

Because the fit uses the signal, it accepts **real-valued data with negative values** (for example phase-corrected real DWI, or signal nulled by an inversion pulse): askadam's L2 loss and the MCMC Gaussian likelihood use each measurement as it is. A log-linear fit (e.g. MRtrix ``dwi2tensor``, FSL ``dtifit``) cannot use non-positive values and is biased at low SNR, where :math:`E[\log S] < \log E[S]`. With magnitude data at low SNR the Rician noise floor is not modelled by the default Gaussian likelihood; use ``mcmc_bayes`` with ``likelihood = 'rician'`` for that.

Reference: `Basser, P.J., Mattiello, J., LeBihan, D., 1994. MR diffusion tensor spectroscopy and imaging. Biophys J 66, 259-267. <https://doi.org/10.1016/S0006-3495(94)80775-1>`_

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

I/O overview
^^^^^^^^^^^^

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
   The data are normalised voxel-wise by the mean b = 0 signal before fitting, so ``S0`` is relative (about 1). ``S0`` in data units is ``out.final.S0 .* out.signalScale`` (askadam) or ``out.median.S0 .* out.signalScale`` (mcmc). Voxels whose mean b = 0 signal is below 1% of its 99th percentile (including negative b = 0 means in real-valued data) are removed from the mask; use ``out.mask`` in later analysis.

.. note::
   Low SNR. On a simulated phantom with real-valued Gaussian noise (485 volumes, b up to 1.6 ms/µm², MD 0.4-0.7 µm²/ms), a weighted log-linear fit underestimated MD by 10 / 30 / 55 % at a per-volume SNR at b = 0 of 8 / 4 / 2. gpuDTI starts from that fit; with the default askadam settings (at most 10000 iterations, default convergence tolerance) it stopped after about 1400 / 3100 iterations at SNR 4 / 2 with an MD bias of about -1 %. Capping the iterations much lower (e.g. ``fitting.iteration = 1000``) leaves the fit near the biased start at low SNR (-4 / -20 % at SNR 4 / 2). The MH posterior mode, median and mean were +3, +6 and +7 % at SNR 2 (the posterior of MD is right-skewed).

.. note::
   For mcmc, ``out.median.derived`` (and ``.mean``, ``.mode``) is computed from the posterior summary of the tensor parameters (e.g. the median of each element), not the posterior of each metric. FA, eigenvalues and V1 are non-linear functions of the tensor, so their posterior summaries can differ, especially at low SNR.

.. note::
   The start (``fitting.start = 'prior'``) is a weighted log-linear fit with weights :math:`S^2` (Salvador et al. 2005); non-positive measurements get weight 0. Voxels with fewer than 7 positive measurements keep the default start.

.. note::
   As with the other model classes, ``fit`` adapts the object's parameter list to the solver and to ``fitting.tensorParam``, so construct a new object for each fit with a different solver.

``estimate()`` also runs GACELLE's automatic GPU memory manager (``utils.find_optimal_segment_3D``) transparently, segmenting large volumes if required. See `Automatic GPU Memory Management <https://gacelle.readthedocs.io/en/latest/advanced/automatic_memory_management.html>`_ for the relevant ``fitting.autoMemManage``, ``fitting.NSegmentUser``, and ``fitting.segmentOverlap`` options.

Example
^^^^^^^

Example script for noise propagation (real-valued data, SNR 10), compared with the log-linear start:

.. literalinclude:: ../../DTI/demo_noise_propagation.m
    :language: matlab

Example script for in vivo data (public demo data ds006181):

.. literalinclude:: ../../DTI/demo_gpuDTI_invivo.m
    :language: matlab

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuDTI`` can be fitted with a hierarchical (population) prior and a spatial prior. With ``fitting.tensorParam = 'MDdeviatoric'`` the prior can be put on MD only. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.
