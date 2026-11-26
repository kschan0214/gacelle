.. _supportedmodels-dki:

gpuDKI
======

gpuDKI fits the diffusion kurtosis model to multi-shell diffusion MRI by non-linear least squares on the signal itself, not on its logarithm:

.. math::

    S(b, \mathbf{g}) = S_0 \, \exp\!\left(-b\, D_{app} + \frac{b^2}{6}\, \bar{D}^2 \sum_{ijkl} W_{ijkl}\, g_i g_j g_k g_l \right), \qquad D_{app} = \mathbf{g}^T \mathbf{D}\, \mathbf{g}

with the diffusion tensor :math:`\mathbf{D}` (6 unique elements, µm²/ms), the kurtosis tensor :math:`\mathbf{W}` (15 unique elements, dimensionless) and :math:`\bar{D}` = trace(D)/3. The apparent kurtosis along :math:`\mathbf{g}` is :math:`K_{app} = \bar{D}^2 W(\mathbf{g}) / D_{app}^2`. b-values are in ms/µm² (1000 s/mm² = 1 ms/µm²); the b-vectors are in the image (voxel-axis) frame of the data. The kurtosis expansion is usually used up to b of about 3 ms/µm²; the class warns above 3.5.

As for :ref:`supportedmodels-dti`, the fit uses the signal, so real-valued data with negative values are used as measured. With the askadam solver the data-fidelity term is set by ``fitting.lossFunction``: askadam's default is ``'L1'`` (mean absolute residual, a robust fit); use ``'L2'`` for least squares, which matches Gaussian noise. Spatial total-variation (TV) regularisation of the kurtosis elements and an optional constraint on the apparent diffusivity and kurtosis are available with askadam (see :ref:`dki-black-voxels`).

Reference: `Jensen, J.H., Helpern, J.A., Ramani, A., Lu, H., Kaczynski, K., 2005. Diffusional kurtosis imaging: the quantification of non-Gaussian water diffusion by means of magnetic resonance imaging. Magn Reson Med 53, 1432-1440. <https://doi.org/10.1002/mrm.20508>`_

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - multi-shell diffusion, one diffusion time, b ≤ 2.5–3 ms/µm² ``[x,y,z,Nvol]``
   * - Fitted parameters
     - ``S0`` (data units), six diffusion tensor elements (µm²/ms), 15 kurtosis tensor elements
   * - Solvers
     - askadam (constraint, spatial TV), mcmc, mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.01, ``decayRate`` 0.002, ``parameterTransform`` ``'linear'``, loss ``'L1'``, start ``'prior'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``DKI/demo_gpuDKI_invivo.m``, ``DKI/demo_noise_propagation.m``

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

``fitting.tensorParam = 'MDdeviatoric'`` replaces the 6 diffusion-tensor elements by MD and 5 deviatoric terms, as in :ref:`supportedmodels-dti`; the 15 kurtosis elements are the same in both. By default only box bounds are applied: neither a positive apparent diffusivity nor a non-negative apparent kurtosis is enforced. ``fitting.constraint`` (askadam) adds both (see :ref:`dki-black-voxels`).

Bounds, default start and MCMC step of each parameter (amplitude parameters relative to the data scale):

.. include:: ../_generated/params_gpuDKI.rst

Options
^^^^^^^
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
   * - fitting.parameterTransform
     - askadam bound handling, 'linear' (default for this class) | 'sigmoid' | 'sine'; see :ref:`askadam-parameter-transform`
   * - fitting.start
     - Starting point method, 'prior' (default, weighted log-linear DKI fit of the positive signal) | 'default' | 1xM parameters array
   * - fitting.lossFunction
     - askadam data-fidelity term, 'L1' (askadam default) | 'L2' (least squares; recommended) | 'huber'
   * - fitting.constraint
     - (askadam, optional) struct: ``lambda`` (default 0 = off), ``Ndir`` (default 64), ``isKmax`` (default true). Penalises :math:`D_{app} < 0`, :math:`K_{app} < 0` and, with ``isKmax``, :math:`K_{app} > 3/(b_{max} D_{app})` over ``Ndir`` directions, as MRtrix ``dwi2tensor -constrain``; see :ref:`dki-black-voxels`
   * - fitting.TVtype
     - (askadam, with ``regmap = 'W'``) ``'element'`` (default; askadam TV, an L1 norm of each kurtosis element separately) | ``'joint'`` (recommended; one smoothed norm of the spatial gradient of the whole kurtosis tensor, independent of the scanner frame; ``TVepsilon`` default 1e-3); see :ref:`dki-black-voxels`
   * - fitting.TVnormalise, fitting.TVscale, fitting.TVprefitIteration
     - (askadam, optional) ``TVnormalise = true`` multiplies the TV ``lambda`` by the noise level: the median per-voxel data loss of a voxel-wise pre-fit (at most ``TVprefitIteration`` iterations, default 500; also used as the starting point), reported in ``out.TVscale``. A given ``TVscale`` skips the pre-fit. Default false (``lambda`` used as given)
   * - fitting.tol
     - askadam stop when the loss is below ``tol``; default 0 for gpuDKI (askadam's generic 1e-3 is above the normalised L2 loss at a b = 0 SNR above about 30, which would stop the fit at its starting point)
   * - fitting.lambda, fitting.regmap, fitting.TVmode, fitting.voxelSize
     - askadam spatial TV regularisation. ``regmap = 'W'`` is short for the 15 kurtosis elements (a scalar ``lambda`` is used for each); any list of parameter names also works, with one ``lambda`` per name. For DKI use ``TVtype = 'joint'`` and ``TVnormalise = true`` (see :ref:`dki-black-voxels`)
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
   The data are normalised voxel-wise by the mean b = 0 signal for the fit; ``S0`` is returned in data units (the fitted relative ``S0`` times ``out.signalScale``; ``out.S0Units = 'data'``). Voxels whose mean b = 0 signal is below 1% of its 99th percentile are removed from the mask; use ``out.mask`` in later analysis. For mcmc, ``out.<estimate>.derived`` is computed from the posterior summary of the parameters, not the posterior of each metric.

.. note::
   As with the other model classes, ``fit`` adapts the object's parameter list to the solver and to ``fitting.tensorParam``, so construct a new object for each fit with a different solver.

More options:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.TVepsilon``
     - 1e-3
     - smoothing of the joint TV norm (``TVtype = 'joint'``)
   * - ``fitting.tol``, ``fitting.convergenceGradTol``
     - 0, 0
     - absolute stopping thresholds switched off
   * - ``fitting.regmap``
     - ``{'S0'}``
     - map(s) regularised by TV; ``'W'`` (or ``'kurtosis'``) = the 15 kurtosis elements

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply; the class defaults are listed in :ref:`askadam-class-defaults`.

.. _dki-black-voxels:

Black voxels in the kurtosis maps: constraint and spatial regularisation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
**Cause.** The apparent kurtosis is :math:`K_{app}(\mathbf{n}) = \bar{D}^2 W(\mathbf{n}) / D_{app}(\mathbf{n})^2`. Where :math:`D_{app}` is small, noise in the kurtosis elements is strongly amplified. This happens mainly perpendicular to coherent white matter (corpus callosum, especially the splenium; corticospinal tract), where the radial diffusivity is a fraction of MD: with MD/RD of about 4 the amplification of :math:`W` in RK is about 16-fold. An unconstrained fit can then return a negative or near-zero radial kurtosis in a few high-FA voxels, which appear as black voxels in RK (and MK) maps, or very large values where :math:`D_{app} \to 0`. Log-linear fits such as MRtrix ``dwi2tensor`` avoid this with their ``-constrain`` option; without constraints they show the same effect.

**Mitigation 1: constraint** (``fitting.constraint``, askadam). The fit is penalised wherever, over ``Ndir`` directions, :math:`D_{app} < 0`, :math:`K_{app} < 0` or (``isKmax = true``) :math:`K_{app} > 3/(b_{max} D_{app})`, the constraints of MRtrix ``dwi2tensor -constrain``. Each violation is converted to the normalised signal error it causes at :math:`b_{max}` and penalised with the same norm as the data term (absolute value for ``'L1'``/``'huber'``, square for ``'L2'``), so ``lambda = 1`` weighs a violation like a residual of the same size whatever the loss and the noise level. The penalty acts only where a constraint is violated; elsewhere the fit is unchanged. It makes the fit several times slower (the penalty is evaluated over ``Ndir`` directions at every iteration).

**Mitigation 2: spatial TV of the kurtosis tensor with a normalised lambda** (``fitting.lambda``, ``regmap = 'W'``, ``TVtype = 'joint'``, ``TVmode = '3D'``, ``voxelSize``, ``TVnormalise = true``; askadam, off by default). The constraint removes the impossible values, but noisy voxels with a low (still valid) RK can remain, and they still look dark in the RK map. Total variation (TV) borrows strength from neighbouring voxels and removes them.

* ``TVtype = 'joint'`` penalises the spatial gradient of the whole kurtosis tensor: one smoothed norm per voxel over the 15 elements and the 3 directions, each element weighted by its multiplicity in the full tensor (1, 4, 6 or 12), so that it does not depend on the orientation of the scanner frame.
* The default ``'element'`` is askadam's TV: an L1 norm of each element separately. In vivo and at a b = 0 SNR of 50, both gave the same results at a matched strength. At an SNR of 20, on strongly anisotropic synthetic tissue with a low MK, ``'element'`` raised the MK median by 23% (``'joint'``: 0%), probably because it shrinks the elements independently and so distorts the tensor. The element-wise L1 norm is also not smooth, so Adam does not settle on a single solution: after 8000 iterations its result still depended on the starting point (MK median 0.381 vs 0.396), whereas the joint TV converged to the same solution from either start (0.382 vs 0.383).
* With ``TVnormalise = true``, ``lambda`` is multiplied by the noise level: the median per-voxel data loss of a voxel-wise pre-fit, which is also used as the starting point. A given ``lambda`` therefore means the same balance between data and smoothness for any loss, SNR or protocol. Without it, the right ``lambda`` changes by orders of magnitude between datasets and between ``'L1'`` and ``'L2'``.
* The cost is a bias. TV pulls each voxel towards its neighbours, which in thin, coherent tracts lowers AK and raises RK, and the maps get smoother.
* TV makes the fit about 2 times slower than the constraint alone (including the pre-fit).

.. code-block:: matlab

    fitting                 = struct('solver', 'askadam', 'lossFunction', 'L2');
    fitting.constraint      = struct('lambda', 1);          % constraint (recommended)
    fitting.lambda          = 0.3;                          % optional spatial TV ...
    fitting.regmap          = 'W';                          % ... of the kurtosis tensor
    fitting.TVtype          = 'joint';
    fitting.TVmode          = '3D';
    fitting.voxelSize       = [2 2 2];                      % mm
    fitting.TVnormalise     = true;                         % normalised lambda
    out = gpuDKI(b, bvec).estimate(data, mask, [], fitting);
    out.TVscale                                             % data-loss scale used for the normalisation

.. figure:: ../getting_started/_images/dki_black_voxels_tv.png
   :width: 100%

   Public demo data (ds006181, sub-01, Δ = 13 ms, b ≤ 2.5 ms/µm²), askadam with the class defaults (``'L2'`` unless stated), 13 slices around the corpus callosum; fit time in the titles. Rows: MK, AK, RK, RK in the splenium (zoom), and the change in RK relative to the constraint-only fit. Without the constraint, black voxels appear in RK (and MK) in the splenium. The constraint removes the negative values (RK < 0.5 in voxels with FA > 0.6: 1.8% → 0.1%), but dark voxels remain in the splenium (zoom). The joint TV with a normalised ``lambda`` of 0.3 removes them; 1 smooths further and visibly lowers AK. The element-wise TV at about a third of the ``lambda`` (0.1, 0.35) gives nearly the same maps. The ``'L1'`` loss leaves the dark splenium voxels like the ``'L2'`` constraint-only fit and is noisier. The last column is MRtrix ``dwi2tensor -dkt -constrain`` (log-linear fit with the same constraints, CPU): its maps and the RK difference to the gpuDKI constraint fit are close (white-matter MK / AK / RK 1.044 / 0.743 / 1.399 against 1.050 / 0.751 / 1.403), it keeps the same dark splenium voxels, and a few voxels at the brain edge differ (bottom right of the difference map). White-matter (FA > 0.3) median AK: 0.751 (constraint), 0.672 and 0.523 (joint TV 0.3 and 1), 0.687 and 0.548 (element TV 0.1 and 0.35), 0.747 (``'L1'``), 0.743 (MRtrix). Script: ``tests/validation/dki_regularisation/dki_options_figure.m`` (the MRtrix column runs when ``GACELLE_MRTRIX_BIN`` points to an MRtrix bin folder with ``dwi2tensor -constrain``).

.. note::
   Example (an in-house in vivo dataset, 2 mm, 250 volumes up to b = 3 ms/µm², b = 0 SNR about 50 in white matter; askadam ``'L2'``).

   * **Constraint**, on a phantom whose truth is a constrained fit of these data (splenium, 871 voxels): without the constraint, 11.6% of the voxels had an RK error above 0.5 and 8.2% an RK below 0.8 (truth 2.8%). With ``lambda`` = 0.1, 1, 10 and 100, the RK error above 0.5 fell to 5.9%, 5.4%, 5.5% and 5.9%, the mean absolute RK error fell from 0.26 to 0.16, and white matter as a whole was unchanged. ``lambda`` = 1 had the fewest large errors, at about 1.7 times the unconstrained fit time (2.7 times at ``lambda`` >= 10). MRtrix ``dwi2tensor -constrain`` on the same phantom: 6.5% above 0.5, mean absolute error 0.60 (a few large outliers). In vivo, the constraint removed all negative RK in the splenium (6% of its voxels without it), and the voxel-wise correlation of RK with MRtrix ``-constrain`` rose from 0.66 to 0.99.
   * **Joint TV with a normalised** ``lambda``, with the constraint, 13 slices around the splenium. Black voxels are counted as RK < 0 or below half the median of the white-matter voxels around them.

     - Black voxels in the splenium: 10.5% (no constraint), 3.3% (constraint), 2.4%, 2.2% and 0.9% (``lambda`` 0.3, 0.6 and 1).
     - Precision (data split into two halves with the same shells), splenium RK: 0.130 (constraint), 0.114, 0.099 and 0.080.
     - The price, as the shift of the medians from the constraint-only fit: splenium AK -7%, -13% and -19%; white-matter AK -3%, -7% and -13%.
     - On a phantom with a known (smoothed) truth, the splenium AK bias was -0.003 at ``lambda`` 0.3 and -0.030 at 1 (truth 0.47). A smoothed truth favours TV, so treat these as lower bounds.
     - ``TVtype = 'element'`` gave the same results at a third of the ``lambda`` (0.1 and 0.35). TV without the constraint left more black voxels in vivo (3.4% in the splenium at ``lambda`` 1), so use both.

.. note::
   Choosing ``lambda``. The constraint ``lambda`` has the same meaning for every loss (0.1-10 behaved alike above; 1 is a reasonable default). With ``TVnormalise = true`` the TV ``lambda`` is normalised by the noise level, but its effect on the maps still depends on the SNR, the resolution and the tissue: at the same ``lambda``, the noisier ds006181 data (data-loss scale 2.8 times that of the in-house data) lost more AK than the in-house data. For the joint TV, ``lambda`` = 0.3 is a mild setting that removes most dark voxels at a few percent of AK, and ``lambda`` = 1 removes nearly all of them at 10-30% of AK (``'element'``: about 0.1 and 0.35). Judge on your data by the RK maps in high-FA white matter and by the medians of AK and RK in a tract of interest. Both penalties are off by default and the default fit is unchanged.

``estimate()`` runs the automatic GPU memory manager, which fits large volumes in partitions (:ref:`automatic_memory_management`).

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuDKI`` can be fitted with a hierarchical (population) prior and a spatial prior. With 22 parameters per voxel, MCMC is slow; check ``out.diagnostics.rhat``. See :ref:`mcmc-bayes`.

Examples
^^^^^^^^
Example script for noise propagation (simulated data):

.. literalinclude:: ../../DKI/demo_noise_propagation.m
    :language: matlab

Example script for in vivo data (public demo data ds006181; constraint, and constraint + joint TV with a normalised ``lambda``):

.. literalinclude:: ../../DKI/demo_gpuDKI_invivo.m
    :language: matlab
