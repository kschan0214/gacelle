.. _supportedmodels-mcmicro:

gpumcmicro
==========

mcmicro estimates neurite volume fraction and intrinsic (microscopic) diffusivity from the spherical mean of multi-shell diffusion MRI, using a two-compartment (intra-/extra-neurite) model with no inter-compartment exchange. When data are acquired at more than one echo time, it additionally fits compartmental R2 (R2a: intra-neurite, R2e: extra-neurite), combining diffusion and relaxation contrast in a single spherical-mean fit.

Reference: `Kaden, E., Kelm, N.D., Carson, R.P., Does, M.D., Alexander, D.C., 2016. Multi-compartment microscopic diffusion imaging. NeuroImage 139, 346-359. <https://doi.org/10.1016/j.neuroimage.2016.06.002>`_

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - spherical means (optionally at several TE) ``[x,y,z,Nvol]``
   * - Fitted parameters
     - intra-axonal fraction ``f``, diffusivity ``D`` (µm²/ms), ``R2a``, ``R2e`` (1/s, multi-TE)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.003, ``decayRate`` 0.002, ``parameterTransform`` ``'sigmoid'``, loss ``'L1'``, start ``'likelihood'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``mcmicro/demo_gpumcmicro_invivo_bayes.m``, ``mcmicro/demo_invivo.m``, ``mcmicro/demo_noise_propagation.m``, ``mcmicro/demo_noise_propagation_wR2.m``

Usage
^^^^^
.. code-block::

    obj = gpumcmicro(b, te);
    [out] = obj.estimate( data, mask, extraData, fitting, pars0);

Model parameters
^^^^^^^^^^^^^^^^
.. literalinclude:: ../../mcmicro/gpumcmicro.m
    :language: matlab
    :lines: 27-31

Bounds, default start and MCMC step of each parameter (amplitude parameters relative to the data scale):

.. include:: ../_generated/params_gpumcmicro.rst

Options
^^^^^^^
``obj = gpumcmicro(b, te);``

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - b
     - 1xNshell b-values vector [ms/um2]
   * - te
     - 1xNshell echo time [s] (Optional; scalar broadcasts to all shells; omitted = single TE, R2a/R2e not fitted)

``[out] = obj.estimate( data, mask, extraData, fitting, pars0);``

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - data
     - 4D DWI, [x,y,z,dwi], full acquisition or rotationally invariant (l=0) signal
   * - mask
     - 3D mask, [x,y,z]
   * - extraData
     - Structure array with additional data (Optional unless noted)
   * - extraData.bval
     - 1D b-values [1xdwi], same order as 'data' [ms/um2] (Optional, only if 'data' is full acquisition)
   * - extraData.bvec
     - 2D b-vector [3xdwi], same order as 'data' (Optional, only if 'data' is full acquisition)
   * - extraData.D
     - 3D fixed intrinsic diffusivity map, [x,y,z] [um2/ms] (Required if fitting.isFitD = false)
   * - fitting
     - Structure array for model parameter estimation (only class-specific options shown)
   * - fitting.solver
     - Solver used for estimation, 'askadam' (default) | 'mcmc'
   * - fitting.start
     - Starting point method, 'likelihood' (default) | 1xM parameters array
   * - fitting.isFitD
     - Intrinsic diffusivity 'D' is a free parameter, true (default) | false. See note below.
   * - pars0
     - Structure array of starting points, one field per model parameter, same spatial size as 'data' (Optional)

.. note::
   ``fitting.isFitD = false`` fixes the intrinsic diffusivity to a supplied map (``extraData.D``) rather than estimating it; the model parameter ``D`` is then dropped from ``modelParams`` entirely rather than held at a constant internal value.

.. note::
   Unlike ``gpuNEXI``, this class does not expose a working ``fitting.lmax`` option: the value is hardcoded to ``0`` everywhere it is used (``prepare_dwi_data``, ``compute_optimisation_weights``, ``estimate_prior``), so only the l=0 (orientation-averaged) rotational invariant is ever fitted. A ``fitting.lmax`` line appears in this file's ``fit()`` docstring but has no effect; it looks like it was copied from a related class and not wired up here.

``estimate()`` runs the automatic GPU memory manager, which fits large volumes in partitions (:ref:`automatic_memory_management`).

More options:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``extraData.te``
     - —
     - echo time of each volume [s] (full acquisition with several TE)
   * - ``fitting.regmap``
     - ``{'f'}``
     - map regularised by askadam TV when ``fitting.lambda`` > 0
   * - ``extraData.noiseSigma``, ``extraData.priorLabels``
     - —
     - noise map and tissue labels for ``mcmc_bayes``

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply; the class defaults are listed in :ref:`askadam-class-defaults`.

In vivo example
^^^^^^^^^^^^^^^
A few slices of the public demo data fitted with the default settings, with MCMC (adaptive Metropolis-Hastings, 2 chains of 4×10\ :sup:`4` iterations) and with the option that matters most for this model. Script: ``tests/validation/model_figures/model_figure.m`` (``model_figure('mcmicro', outDir)``).

.. image:: ../_images/models/mcmicro_figure.png
   :width: 100%

.. include:: ../_generated/figure_notes/mcmicro.rst

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpumcmicro`` can be fitted with a hierarchical (population) prior and a spatial prior. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

Example script for in vivo data with the hierarchical prior (BSP) and the hierarchical + spatial prior:

.. literalinclude:: ../../mcmicro/demo_gpumcmicro_invivo_bayes.m
    :language: matlab

Examples
^^^^^^^^
Example script for noise propagation:

.. literalinclude:: ../../mcmicro/demo_noise_propagation.m
    :language: matlab

Example script for in vivo data:

.. literalinclude:: ../../mcmicro/demo_invivo.m
    :language: matlab
