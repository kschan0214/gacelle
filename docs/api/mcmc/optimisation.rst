.. _api-mcmc-optimisation:

mcmc.optimisation
===================

Wrapper function for mcmc.metropolis_hastings and mcmc.goodman_weare.

Usage
-----

.. code-block::

    obj = mcmc;
    out = obj.optimisation( data, mask, weights, parameters, fitting, FWDfunc, varargin);

I/O overview
------------

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - data
     - (Unmasked) N-D (imaging) data  , first 3 dimensions reserved for spatial info (x,y,z)
   * - mask
     - [1 or 3]D signal mask
   * - weights
     - N-D weights, same dimension as 'data' (optional)
   * - parameters
     - structure variable containing starting points of all model parameters to be estimated
   * - fitting
     - structure contains fitting algorithm parameters
   * - fitting.modelParams
     - 1xM cell variable,    name of the model parameters, e.g. {'S0','R2star','noise'};
   * - fitting.lb
     - 1xM numeric variable, fitting lower bound, same order as field 'modelParams', e.g. [0.5, 0, 0.001];
   * - fitting.ub
     - 1xM numeric variable, fitting upper bound, same order as field 'modelParams', e.g. [2, 1, 0.1];
   * - fitting.algorithm
     - 'MH' (Metropolis-Hastings, default) | 'ensemble' (affine-invariant ensemble; legacy label 'GW')
   * - fitting.iteration
     - number of MCMC iterations (default 2e5)
   * - fitting.repetition
     - number of independent chains (default 1)
   * - fitting.thinning
     - keep every n-th sample (default 20)
   * - fitting.burnin
     - iterations discarded at the start: a fraction (< 1) of ``iteration`` or a number (≥ 1) (default 0.1)
   * - fitting.xStepSize
     - step size of model parameter in MCMC proposal, same size and order as 'modelParams' ('MH' only)
   * - fitting.StepSize
     - stretch-move scale ('ensemble' only, default 2)
   * - fitting.Nwalker
     - number of walkers ('ensemble' only, default 50)
   * - fitting.metric
     - cell of posterior summaries, 'mean' | 'std' | 'median' | 'iqr' | 'mode' (default {'mean','std'})
   * - FWDfunc
     - function handle for forward signal generation; size of the output must match size of 'data'
   * - varargin
     - additional input for FWDfunc other than 'parameter' and 'mask' (same order as FWDfunc)

.. list-table::
   :widths: 24 76
   :header-rows: 1

   * - Output
     - Description
   * - out
     - structure contains optimisation result
   * - out.posterior
     - structure contains MCMC posterior samples
   * - out.posterior.(modelParams{k})
     - Model parameter MCMC posterior samples, masked and unshaped for memory preservation
   * - out.{metric}.(modelParams{k})
     - Posterior statistics chosen in fitting.metric

.. note::
    'noise' is always required in fitting.modelParams.

Opt-in sampler options
----------------------

``fitting.parameterTransform``, ``fitting.updateScheme``, ``fitting.adaptStepSize``, ``fitting.adaptInterval``, ``fitting.adaptTarget``, ``fitting.adaptCovariance`` and ``fitting.overdisp`` (``'MH'``; ``'ensemble'`` supports ``parameterTransform`` only). All are off by default; setting any of them runs the adaptive sampler and adds ``out.diagnostics`` (acceptance, step sizes, R-hat, ESS) and ``out.settings`` to the output. See :ref:`mcmc-sampler-options`.

For hierarchical and spatial priors, use the experimental subclass ``mcmc_bayes`` (:ref:`api-mcmc_bayes-optimisation`, :ref:`mcmc-bayes`).

Memory management
-------------------

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.autoMemManage``
     - ``true``
     - See :doc:`/advanced/automatic_memory_management` - segments the input into density-balanced, halo-padded chunks fitted sequentially when the full volume would not fit in available VRAM. Applies to ``mcmc.m`` the same way it does to ``askadam.m``.
   * - ``fitting.segmentOverlap``
     -
     - See :doc:`/advanced/automatic_memory_management`
   * - ``fitting.NSegmentUser``
     -
     - See :doc:`/advanced/automatic_memory_management`

.. note::
    ``fitting.algorithm = 'ensemble'`` additionally supports
    ``fitting.Ensembleupdate`` (fixed-anchor/"redblack" walker updates) -
    see :ref:`api-mcmc-goodman_weare`.

See also :ref:`tutorial-mcmc_basic_tutorial`.
