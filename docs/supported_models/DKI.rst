.. _supportedmodels-dki:
.. role::  raw-html(raw)
    :format: html

gpuDKI
======

gpuDKI fits the diffusion kurtosis model to multi-shell diffusion MRI by non-linear least squares on the signal itself, not on its logarithm:

.. math::

    S(b, \mathbf{g}) = S_0 \, \exp\!\left(-b\, D_{app} + \frac{b^2}{6}\, \bar{D}^2 \sum_{ijkl} W_{ijkl}\, g_i g_j g_k g_l \right), \qquad D_{app} = \mathbf{g}^T \mathbf{D}\, \mathbf{g}

with the diffusion tensor :math:`\mathbf{D}` (6 unique elements, µm²/ms), the kurtosis tensor :math:`\mathbf{W}` (15 unique elements, dimensionless) and :math:`\bar{D}` = trace(D)/3. The apparent kurtosis along :math:`\mathbf{g}` is :math:`K_{app} = \bar{D}^2 W(\mathbf{g}) / D_{app}^2`. b-values are in ms/µm² (1000 s/mm² = 1 ms/µm²); the b-vectors are in the image (voxel-axis) frame of the data. The kurtosis expansion is usually used up to b of about 3 ms/µm²; the class warns above 3.5.

As for :ref:`supportedmodels-dti`, the fit uses the signal, so real-valued data with negative values are used as measured, and the Gaussian likelihood is that of real-valued data. Spatial total-variation (TV) regularisation of the kurtosis elements is available with the askadam solver (see below).

Reference: `Jensen, J.H., Helpern, J.A., Ramani, A., Lu, H., Kaczynski, K., 2005. Diffusional kurtosis imaging: the quantification of non-Gaussian water diffusion by means of magnetic resonance imaging. Magn Reson Med 53, 1432-1440. <https://doi.org/10.1002/mrm.20508>`_

Usage
^^^^^

.. code-block::

    obj = gpuDKI(b, bvec);
    [out] = obj.estimate( data, mask, extraData, fitting, pars0);

Model parameters
^^^^^^^^^^^^^^^^

.. literalinclude:: ../../DKI/gpuDKI.m
    :language: matlab
    :lines: 7-14,23-30

``fitting.tensorParam = 'MDdeviatoric'`` replaces the 6 diffusion-tensor elements by MD and 5 deviatoric terms, as in :ref:`supportedmodels-dti`; the 15 kurtosis elements are the same in both. Neither positive definiteness of D nor a non-negative apparent kurtosis is enforced (box bounds only).

I/O overview
^^^^^^^^^^^^

``obj = gpuDKI(b, bvec);``

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Input
     - Description
   * - b
     - b-value of each volume of 'data', same order [ms/um2]; b = 0 volume(s) and at least 2 non-zero b-values
   * - bvec
     - gradient directions [3,Nb] (or [Nb,3]) in the image frame of 'data'; at least 15 non-collinear directions (rank of the DKI design 22)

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
   * - fitting.solver
     - Solver used for estimation, 'askadam' (default) | 'mcmc'
   * - fitting.tensorParam
     - Diffusion-tensor parametrisation, 'elements' (default) | 'MDdeviatoric'
   * - fitting.start
     - Starting point method, 'prior' (default, weighted log-linear DKI fit of the positive signal) | 'default' | 1xM parameters array
   * - fitting.lambda, fitting.regmap, fitting.TVmode, fitting.voxelSize
     - askadam spatial TV regularisation. ``regmap = 'W'`` is short for the 15 kurtosis elements (a scalar ``lambda`` is used for each); any list of parameter names also works, with one ``lambda`` per name
   * - pars0
     - Structure array of starting points, one field per model parameter, same spatial size as 'data' (Optional)

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Output
     - Description
   * - out.final / out.median, out.mean, ...
     - Parameter maps (askadam / mcmc)
   * - out.<estimate>.derived
     - Metrics of each point estimate (``out.final.derived``, ``out.min.derived`` for askadam; ``out.mean/.median/.mode.derived`` for mcmc): the DTI metrics of :ref:`supportedmodels-dti` (MD, AD, RD, FA, V1, L, nonPSD) and MK, AK, RK
   * - out.signalScale
     - Mean b = 0 signal used to normalise the data
   * - out.mask
     - Final signal mask

.. note::
   Spatial regularisation. On a semi-synthetic phantom (in vivo DKI truth, 2 mm, 250 volumes up to b = 3 ms/µm², real-valued Gaussian noise), 3D TV on the 15 kurtosis elements (``regmap = 'W'``, ``TVmode = '3D'``, ``voxelSize = [2 2 2]``) with ``lambda`` of 3e-4 to 1e-3 halved the median absolute MK error in white matter at a b = 0 SNR of 10 (0.10 to 0.05) and lowered it by 30% at SNR 20, without losing fine structure (correlation of the high-pass MK with the truth unchanged or higher); at SNR 40 it changed little. ``lambda`` of 3e-3 and above biased AK and blurred the maps. TV made the fit 2-4 times slower. ``lambda`` depends on the data normalisation and voxel size, so check a few values on your data.

.. note::
   MK, AK and RK are computed numerically, as MRtrix ``tensor2metric``: MK is the mean of :math:`K_{app}` over 256 directions (``obj.Ndir_metric``), AK is :math:`K_{app}` along V1 and RK the mean over 20 directions perpendicular to V1.

.. note::
   The data are normalised voxel-wise by the mean b = 0 signal, so ``S0`` is relative. Voxels whose mean b = 0 signal is below 1% of its 99th percentile are removed from the mask; use ``out.mask`` in later analysis. For mcmc, ``out.<estimate>.derived`` is computed from the posterior summary of the parameters, not the posterior of each metric.

.. note::
   As with the other model classes, ``fit`` adapts the object's parameter list to the solver and to ``fitting.tensorParam``, so construct a new object for each fit with a different solver.

``estimate()`` also runs GACELLE's automatic GPU memory manager (``utils.find_optimal_segment_3D``) transparently, segmenting large volumes if required. TV regularisation acts within each segment. See `Automatic GPU Memory Management <https://gacelle.readthedocs.io/en/latest/advanced/automatic_memory_management.html>`_.

Example
^^^^^^^

Example script for noise propagation (simulated data):

.. literalinclude:: ../../DKI/demo_noise_propagation.m
    :language: matlab

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuDKI`` can be fitted with a hierarchical (population) prior and a spatial prior. With 22 parameters per voxel, MCMC is slow; check ``out.diagnostics.rhat``. See :ref:`mcmc-bayes`.
