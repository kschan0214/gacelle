.. _supportedmodels-ivim:

gpuIVIM
=======

gpuIVIM fits the bi-exponential intravoxel incoherent motion (IVIM) model to multi-b diffusion MRI:

.. math::

    S(b) = S_0 \left[ f\,e^{-b D^*} + (1-f)\,e^{-b D} \right]

with perfusion fraction :math:`f`, tissue diffusion coefficient :math:`D` and pseudo-diffusion coefficient :math:`D^*`. b-values are in ms/µm² (1000 s/mm² = 1 ms/µm²), as in GACELLE's other diffusion models, so D and D* are in µm²/ms. The default bounds are D in [0, 3.5] and D* in [0, 100] µm²/ms; with MCMC the default lower bound of D* is 3 µm²/ms (see :ref:`ivim-choosing-solver`). D* > D is not enforced, so set ``fitting.lb``/``fitting.ub`` (order S0, f, D, Dstar, plus noise for mcmc) to constrain it, e.g. for body imaging.

Reference: `Le Bihan, D., Breton, E., Lallemand, D., Aubin, M.L., Vignaud, J., Laval-Jeantet, M., 1988. Separation of diffusion and perfusion in intravoxel incoherent motion MR imaging. Radiology 168, 497-505. <https://doi.org/10.1148/radiology.168.2.3393671>`_

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - low-b diffusion ``[x,y,z,Nb]`` (b up to about 1 ms/µm²)
   * - Fitted parameters
     - ``S0`` (data units), perfusion fraction ``f``, ``D`` and ``Dstar`` (µm²/ms)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.003, ``decayRate`` 0.002, ``parameterTransform`` ``'sigmoid'``, loss ``'L1'``, start ``'prior'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``IVIM/demo_noise_propagation.m``; ``IVIM/demo_gpuIVIM_invivo.m`` (OSIPI TF2.4 brain data, Zenodo 22959607, CC-BY 4.0)

Usage
^^^^^
.. code-block::

    obj = gpuIVIM(b);
    [out] = obj.estimate( data, mask, extraData, fitting, pars0);

Model parameters
^^^^^^^^^^^^^^^^
.. literalinclude:: ../../IVIM/gpuIVIM.m
    :language: matlab
    :lines: 8-12,23-27

Bounds, default start and MCMC step of each parameter (amplitude parameters relative to the data scale):

.. include:: ../_generated/params_gpuIVIM.rst

Options
^^^^^^^
``obj = gpuIVIM(b);``

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Input
     - Description
   * - b
     - b-value of each volume of 'data', same order [ms/um2]; at least 3 distinct values

``[out] = obj.estimate( data, mask, extraData, fitting, pars0);``

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Input
     - Description
   * - data
     - 4D DWI, [x,y,z,dwi], one volume per b-value (direction-averaged or trace-weighted)
   * - mask
     - 3D mask, [x,y,z]
   * - extraData
     - ``[]``, or ``.noiseSigma`` / ``.priorLabels`` for ``mcmc_bayes`` (:ref:`mcmc-bayes`)
   * - fitting
     - Structure array for model parameter estimation (only class-specific options shown)
   * - fitting.solver
     - Solver used for estimation, 'askadam' (default) | 'mcmc'
   * - fitting.start
     - Starting point method, 'prior' (default, segmented fit) | 'default' | 1xM parameters array
   * - fitting.bThreshold
     - b-value separating the diffusion (b >= bThreshold) and perfusion regimes in the segmented start, 0.2 [ms/um2]
   * - pars0
     - Structure array of starting points, one field per model parameter, same spatial size as 'data' (Optional)

.. note::
   The data are normalised voxel-wise by the mean signal at the lowest b-value before fitting; ``out.signalScale`` holds that normalisation, and ``S0`` is returned in data units (the fitted relative ``S0`` times ``out.signalScale``; ``out.S0Units = 'data'``). Background voxels (lowest-b signal below 1% of its 99th percentile) are removed from the mask; use ``out.mask`` in later analysis.

.. note::
   The segmented start fits D and the intercept by a log-linear fit on ``b >= bThreshold``, sets ``f = 1 - intercept/S0``, and fits D* to the residual on ``b < bThreshold``. Voxels where a step is not possible keep the default starting point.

.. note::
   As with the other model classes, ``fit`` adapts the object's parameter list to the solver (``noise`` exists for mcmc only), so construct a new object for each fit with a different solver.

``estimate()`` runs the automatic GPU memory manager, which fits large volumes in partitions (:ref:`automatic_memory_management`).

More options:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.regmap``
     - ``{'f'}``
     - map regularised by askadam TV when ``fitting.lambda`` > 0

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply; the class defaults are listed in :ref:`askadam-class-defaults`.

.. _ivim-choosing-solver:

Choosing a solver and settings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

From the benchmark below (brain phantom, b-values 0-900 s/mm²):

* **askadam (default):** fast (about 30-60 s for a whole brain) and robust for ``f`` and ``D``. ``D*`` stays well below
  the truth unless the SNR is high (median −46% at b = 0 SNR 200, −80% at SNR 10-50): the fit stays close to its
  segmented start. ``parameterTransform = 'linear'`` or ``initialLearnRate = 1e-2`` with ``decayRate = 0`` bring
  ``D*`` close to the truth at SNR 200 (−7% and −3%) but make ``f`` noisier below SNR 100, so they are not the default.
* **MCMC:** the most accurate voxel-wise estimates of ``D*`` (relative RMSE 37% at SNR 50, against 78-93% for the
  other voxel-wise fits). Report the **posterior median**: the posterior of ``f`` is right-skewed. When ``D*``
  approaches ``D`` the two exponentials merge and ``f`` is free, so the posterior has a long ridge up to ``f = 1``;
  gpuIVIM therefore sets ``D* >= 3`` µm²/ms by default for MCMC (``fitting.lb`` overrides it). This halved the error of
  ``f`` at SNR 50 and changed nothing at SNR 200.
* **Low SNR (b = 0 SNR below about 50):** all voxel-wise fits give noise-dominated ``f`` and ``D*`` maps. The
  hierarchical prior of ``mcmc_bayes`` (on ``f`` and ``D``, one population per tissue label), optionally with the
  spatial prior, gave by far the lowest errors of ``f`` and ``D`` (below). Spatial total variation on ``f`` and ``D``
  with askadam (3D, ``lambda`` 1e-3 divided by the typical value of each map) roughly halved the error of ``f`` at a
  2-3 times longer run time, and does not help ``D*``.
* The b-value cut-off of the segmented start (``fitting.bThreshold``) was 0.3 ms/µm² for brain data, as in the IVIM
  consensus fit (below).

Benchmark: OSIPI brain phantom
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The brain digital reference object (DRO) of the OSIPI Task Force 2.4 IVIM code collection
(`github.com/OSIPI/TF2.4_IVIM-MRI_CodeCollection <https://github.com/OSIPI/TF2.4_IVIM-MRI_CodeCollection>`_, data
`Zenodo 22959607 <https://zenodo.org/records/22959607>`_) was generated with OSIPI's own code (diffusive regime: grey
matter ``f`` 0.044, ``D`` 0.81, ``D*`` 84 µm²/ms; white matter 0.033, 0.86, 76; CSF ``D`` 3.0; 17 b-values 0-900
s/mm²; 3 mm voxels, 67,102 brain voxels) with Rician noise at b = 0 SNR 10, 20, 50, 100 and 200. Every method fitted
the whole volume; errors were measured on 2000 random voxels per tissue that are pure (tissue fraction ≥ 0.99).
GACELLE: askadam (class defaults, ``bThreshold`` 0.3), askadam with 3D TV, MCMC (adaptive Metropolis-Hastings, 4
chains of 10\ :sup:`5` iterations, ``D* >= 3``), ``mcmc_bayes`` with a hierarchical prior on ``f`` and ``D`` per tissue
label (5×10\ :sup:`4` iterations; population R-hat ≤ 1.07) and with the spatial prior as well (``tau`` 2.5). OSIPI
(Python wrappers, 16 CPU workers): ``TF_reference_IVIMfit`` (the segmented consensus fit, threshold 300 s/mm²),
``IAR_LU_biexp`` and ``OGC_AmsterdamUMC_Bayesian_biexp``.

.. list-table:: Grey matter: median relative error / relative RMSE (%); fit time of the whole volume (SNR 50, shared GPU / 16 CPU workers, indicative)
   :widths: 30 10 10 10 10 10 10 10
   :header-rows: 1

   * - Method
     - SNR 10 ``f``
     - ``D``
     - ``D*``
     - SNR 50 ``f``
     - ``D``
     - ``D*``
     - time
   * - GACELLE askadam
     - +11 / 326
     - −11 / 33
     - −77 / 82
     - +12 / 93
     - −3 / 9
     - −83 / 80
     - 36 s
   * - GACELLE askadam + 3D TV (``f``, ``D``)
     - −13 / 183
     - −7 / 25
     - −76 / 81
     - 0 / 53
     - −2 / 6
     - −79 / 78
     - 103 s
   * - GACELLE MCMC (``D* >= 3``, median)
     - +96 / 183
     - −9 / 19
     - −41 / 46
     - +3 / 43
     - −1 / 4
     - −31 / 37
     - 8-19 min
   * - GACELLE ``mcmc_bayes``, hierarchical (``f``, ``D``)
     - −15 / 37
     - −3 / 5
     - −40 / 41
     - −15 / 32
     - −1 / 1
     - −28 / 35
     - 23 min
   * - GACELLE ``mcmc_bayes``, hierarchical + spatial
     - −13 / 15
     - −2 / 4
     - −40 / 41
     - −9 / 20
     - −1 / 1
     - −27 / 36
     - 57 min
   * - OSIPI ``TF_reference_IVIMfit`` (consensus)
     - −8 / 292
     - 0 / 41
     - −88 / 93
     - +2 / 81
     - 0 / 8
     - −54 / 93
     - 23 s
   * - OSIPI ``IAR_LU_biexp``
     - +130 / 286
     - −11 / 28
     - −85 / 91
     - +19 / 65
     - −2 / 6
     - −44 / 81
     - 13 s
   * - OSIPI ``OGC_AmsterdamUMC_Bayesian_biexp``
     - +137 / 293
     - −11 / 29
     - −88 / 93
     - +17 / 61
     - −1 / 6
     - −18 / 90
     - 76 s

.. image:: ../_images/models/IVIM_osipi_dro_snr50.png
   :width: 100%

.. image:: ../_images/models/IVIM_osipi_dro_snr.png
   :width: 100%

Notes:

* At SNR 200 all methods recover ``D`` (median errors within ±1%) and ``f`` (within ±1%; ``mcmc_bayes`` −2%,
  askadam −12%, with TV −11%); the ``D*`` RMSE was 14% (``mcmc_bayes``), 15% (MCMC), 35-61% (OSIPI) and 60% (askadam).
* The shrinkage of the population prior fades with SNR: grey matter ``f`` −15% at SNR 50, −6% at SNR 100 and −2% at
  SNR 200 (hierarchical prior; with the spatial prior −9%, −5% and −2%), while ``mcmc_bayes`` keeps the lowest RMSE of
  ``f`` and ``D`` at every SNR.
* The DRO has one parameter set per tissue. This suits population and spatial priors (and TV); in real tissue,
  which varies within a tissue type, their gain is smaller and they bias atypical voxels towards their tissue mean
  (here ``f`` −9 to −26%).
* With the Rician likelihood of ``mcmc_bayes`` and the known noise level, the MCMC results were practically the same
  as with the default Gaussian likelihood at these SNRs.

Scripts: ``tests/validation/ivim_osipi/`` (``README.md`` lists the steps; data and results are not part of the
repository). The figure notes of the model pages are generated with ``tests/validation/model_figures/figure_notes.py``.

In vivo example
^^^^^^^^^^^^^^^

Three central slices of the OSIPI TF2.4 in vivo brain data (3T, 15 b-values 0-1000 s/mm², 6 directions; Zenodo
22959607, CC-BY 4.0), fitted with askadam, MCMC (adaptive Metropolis-Hastings, 2 chains of 4×10\ :sup:`4` iterations) and
``mcmc_bayes`` with the hierarchical prior on ``f`` and ``D`` per tissue. Script: ``tests/validation/model_figures/model_figure.m``
(``model_figure('IVIM', outDir)``); demo: ``IVIM/demo_gpuIVIM_invivo.m``.

.. image:: ../_images/models/IVIM_figure.png
   :width: 100%

.. include:: ../_generated/figure_notes/IVIM.rst

The same slab and masks fitted with the three OSIPI fits of the benchmark (Python; script
``tests/validation/ivim_osipi/invivo_osipi.py``):

.. image:: ../_images/models/IVIM_invivo_osipi.png
   :width: 100%

.. list-table:: Medians in the grey (GM) and white matter (WM) masks of the data set; D and D* in µm²/ms
   :widths: 34 11 11 11 11 11 11
   :header-rows: 1

   * - Fit
     - GM ``f``
     - GM ``D``
     - GM ``D*``
     - WM ``f``
     - WM ``D``
     - WM ``D*``
   * - GACELLE askadam
     - 0.125
     - 0.75
     - 8.0
     - 0.090
     - 0.67
     - 6.3
   * - GACELLE MCMC (median)
     - 0.091
     - 0.79
     - 22.6
     - 0.057
     - 0.71
     - 24.4
   * - GACELLE ``mcmc_bayes``, hierarchical ``f``, ``D`` (median)
     - 0.077
     - 0.81
     - 22.0
     - 0.039
     - 0.73
     - 29.1
   * - OSIPI ``TF_reference_IVIMfit`` (consensus)
     - 0.092
     - 0.78
     - 9.2
     - 0.063
     - 0.70
     - 7.6
   * - OSIPI ``IAR_LU_biexp``
     - 0.114
     - 0.76
     - 6.6
     - 0.083
     - 0.68
     - 5.0
   * - OSIPI ``OGC_AmsterdamUMC_Bayesian_biexp``
     - 0.113
     - 0.76
     - 10.0
     - 0.081
     - 0.68
     - 7.8

``D`` agrees between all fits (0.75-0.81 in GM). ``f`` from MCMC matches the consensus fit (0.091 vs 0.092 in GM),
askadam is close to the two OSIPI least-squares fits, and the hierarchical prior gives the lowest ``f``. ``D*`` from
MCMC (22-29) is about three times that of askadam and the OSIPI fits (5-10); in the phantom, the MCMC ``D*`` was the
closest to the truth (see the benchmark above).

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuIVIM`` can be fitted with a hierarchical (population) prior and a spatial prior. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

See :ref:`tutorial-mcmc_bayes_tutorial` for a worked example. The population mean of ``D*`` mixed slowly in the benchmark above (R-hat 1.1-1.2 after 5×10\ :sup:`4` iterations), so the hierarchical prior there was put on ``f`` and ``D`` only (``prior.hierarchical = struct('params', {{'f','D'}})``), which converged; check ``out.hyper.rhat`` with care.

Examples
^^^^^^^^
Example script for noise propagation:

.. literalinclude:: ../../IVIM/demo_noise_propagation.m
    :language: matlab

In vivo data (OSIPI TF2.4 brain data):

.. literalinclude:: ../../IVIM/demo_gpuIVIM_invivo.m
    :language: matlab
