.. _supportedmodels-ivim:

gpuIVIM
=======

gpuIVIM fits the bi-exponential intravoxel incoherent motion (IVIM) model to multi-b diffusion MRI:

.. math::

    S(b) = S_0 \left[ f\,e^{-b D^*} + (1-f)\,e^{-b D} \right]

with perfusion fraction :math:`f`, tissue diffusion coefficient :math:`D` and pseudo-diffusion coefficient :math:`D^*`. b-values are in ms/µm² (1000 s/mm² = 1 ms/µm²), as in GACELLE's other diffusion models, so D and D* are in µm²/ms. The default bounds follow BayesIVIM (D in [0, 2.5], D* in [0, 50] µm²/ms) and suit brain IVIM; D* > D is not enforced, so set ``fitting.lb``/``fitting.ub`` (order S0, f, D, Dstar, plus noise for mcmc) to constrain it, e.g. for body imaging.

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
     - ``IVIM/demo_noise_propagation.m``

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

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuIVIM`` can be fitted with a hierarchical (population) prior and a spatial prior. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

See :ref:`tutorial-mcmc_bayes_tutorial` for a worked example. In our tests the IVIM population prior mixed slowly (see the convergence warning in :ref:`mcmc-bayes`), so check ``out.hyper.rhat`` with care.

Examples
^^^^^^^^
Example script for noise propagation:

.. literalinclude:: ../../IVIM/demo_noise_propagation.m
    :language: matlab
