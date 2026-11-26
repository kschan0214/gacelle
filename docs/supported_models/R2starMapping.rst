.. _supportedmodels-R2starMapping:

gpuR2starMapping
================

Mono-exponential R2* mapping from multi-echo gradient-echo (GRE) data:

.. math::

    S(TE) = M_0 \, e^{-R_2^* \, TE}.

It is the simplest model in GACELLE and a good first fit to check data and settings. Mono-exponential R2* fitting is a
standard technique without one defining reference; the same decay appears in :ref:`supportedmodels-JointR1R2star`.

At a glance
^^^^^^^^^^^

.. list-table::
   :widths: 25 75

   * - Data
     - multi-echo GRE, magnitude (or phase-corrected real) ``[x,y,z,Necho]``
   * - Fitted parameters
     - ``M0`` (data units), ``R2star`` (1/s)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.03, ``decayRate`` 5e-4, ``parameterTransform`` ``'linear'``, loss ``'L1'``, start
       ``'prior'`` (log-linear fit)
   * - Demos
     - ``R2star/demo_gpuR2starMapping_NoisePropagation.m``, ``demo_gpuR2starMapping_invivo.m``,
       ``demo_gpuR2starMapping_invivo_bayes.m`` (public data zenodo 22666992)

Usage
^^^^^

.. code-block:: matlab

    obj = gpuR2starMapping(te);                            % te: echo times [s]
    out = obj.estimate(data, mask, fitting);               % note the order: fitting before extraData
    out = obj.estimate(data, mask, fitting, extraData);    % extraData only for mcmc_bayes inputs
    R2s = out.final.R2star;                                % askadam; out.mean.R2star etc. for mcmc

Model parameters
^^^^^^^^^^^^^^^^

``M0`` is fitted relative to the data scale (the 98th percentile of the masked signal) and returned in data units;
``R2star`` is in 1/s. ``noise`` (relative to the data scale) is sampled by MCMC only.

.. include:: ../_generated/params_gpuR2starMapping.rst

Options
^^^^^^^

.. list-table::
   :widths: 26 16 58
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``te`` (constructor)
     - —
     - echo times [s], one per echo
   * - ``data``, ``mask``
     - —
     - ``[x,y,z,Necho]`` and ``[x,y,z]``; if ``mask`` is empty it is made by thresholding the first echo at 5% of its
       maximum
   * - ``fitting.solver``
     - ``'askadam'``
     - ``'askadam'`` | ``'mcmc'``
   * - ``fitting.start``
     - ``'prior'``
     - ``'prior'``: closed-form log-linear fit; ``'default'``: the start column above; or a ``[1xM]`` vector
   * - ``fitting.signalMode``
     - ``'magnitude'``
     - signal used for the closed-form start: ``'magnitude'`` (abs) or ``'real'`` (signed, phase-corrected data).
       The model is always fitted to ``data`` as given
   * - ``fitting.isWeighted``
     - false
     - weight each echo in the loss (see ``weightMethod``)
   * - ``fitting.weightMethod``
     - ``'1stecho'``
     - how the echo weights are computed: ``'1stecho'`` or ``'norm'``
   * - ``fitting.weightPower``
     - 2
     - power of the weights
   * - ``fitting.*`` (solver)
     - see :ref:`askadam-class-defaults`
     - all askadam options (:ref:`askadam-overview`) and MCMC options (:ref:`mcmc-overview`)
   * - ``extraData.noiseSigma``
     - —
     - noise SD of one magnitude measurement (data units, scalar or ``[x,y,z]``), for ``mcmc_bayes`` Rician
       likelihoods (:ref:`mcmc-bayes`)
   * - ``extraData.priorLabels``
     - —
     - tissue labels ``[x,y,z]`` for ``mcmc_bayes`` population priors

Outputs
^^^^^^^

``out.final`` / ``out.min`` (askadam) or ``out.<metric>`` (mcmc) with ``M0`` and ``R2star`` maps; askadam also returns
the loss maps (``loss``, ``resloss``). See :ref:`output_handling`.

In vivo example
^^^^^^^^^^^^^^^

Three slices of the public GRE demo data (first flip angle), fitted with askadam (default settings), askadam with echo
weighting and MCMC (adaptive Metropolis-Hastings, 2 chains of 4×10\ :sup:`4` iterations). Script:
``tests/validation/model_figures/model_figure.m`` (``model_figure('R2star', outDir)``).

.. image:: ../_images/models/R2star_figure.png
   :width: 100%

.. include:: ../_generated/figure_notes/R2star.rst

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'`` the class can be fitted with a population
(hierarchical) and a spatial prior; the coupled priors need the whole volume in one GPU partition. See
:ref:`mcmc-bayes` and the example below.

Limitations
^^^^^^^^^^^

* Mono-exponential: multi-compartment decay (e.g. myelin water) and macroscopic field gradients bias R2*; use
  :ref:`supportedmodels-GREMWI` for the former.
* Magnitude data at long echo times reach the Rician noise floor, which lowers R2*. Use real-valued data with
  ``signalMode = 'real'``, exclude late echoes, or a Rician likelihood with ``mcmc_bayes``.

Examples
^^^^^^^^

Noise propagation (simulated data):

.. literalinclude:: ../../R2star/demo_gpuR2starMapping_NoisePropagation.m
    :language: matlab

In vivo data:

.. literalinclude:: ../../R2star/demo_gpuR2starMapping_invivo.m
    :language: matlab

In vivo data with the population and spatial priors:

.. literalinclude:: ../../R2star/demo_gpuR2starMapping_invivo_bayes.m
    :language: matlab
