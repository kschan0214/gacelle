.. _api-mcmc-goodman_weare:

mcmc.goodman_weare
==================

Usage
-----

.. code-block::

    obj = mcmc;
    xPosterior = obj.goodman_weare(y,x0,weights,fitting,modelFWD,varargin)

I/O overview
------------

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - y
     - measurements, [Nmeas, Nvoxels]
   * - x0
     - structure variable containing starting points of all model parameters to be estimated
   * - weights
     - N-D weights, same dimension as 'data' (optional)
   * - fitting
     - structure contains fitting algorithm parameters
   * - fitting.modelParams
     - 1xM cell variable,    name of the model parameters, e.g. {'S0','R2star','noise'};
   * - fitting.lb
     - 1xM numeric variable, fitting lower bound, same order as field 'modelParams', e.g. [0.5, 0, 0.001];
   * - fitting.ub
     - 1xM numeric variable, fitting upper bound, same order as field 'modelParams', e.g. [2, 1, 0.1];
   * - fitting.iteration
     - number of MCMC iterations (default 2e5)
   * - fitting.repetition
     - number of independent chains (default 1)
   * - fitting.thinning
     - keep every n-th sample (default 20)
   * - fitting.burnin
     - iterations discarded at the start: a fraction (< 1) of ``iteration`` or a number (≥ 1) (default 0.1)
   * - fitting.StepSize
     - stretch-move scale ('ensemble' only, default 2)
   * - fitting.Nwalker
     - number of walkers ('ensemble' only, default 50)
   * - FWDfunc
     - function handle for forward signal generation; size of the output must match size of 'data'
   * - varargin
     - additional input for FWDfunc other than 'parameter' and 'mask' (same order as FWDfunc)

.. list-table::
   :widths: 24 76
   :header-rows: 1

   * - Output
     - Description
   * - xPosterior
     - structure contains MCMC posterior samples
   * - xPosterior.(modelParams{k})
     - Model parameter MCMC posterior samples

.. note::
    'noise' is always required in fitting.modelParams.

Ensemble update scheme
-----------------------

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.Ensembleupdate``
     - ``'simultaneous'``
     - ``'simultaneous'``: original behaviour - all walkers proposed/updated in one pass using a single derangement as partners. ``'redblack'``: affine-invariance-correct parallel update (Foreman-Mackey et al. 2013) - splits the ensemble into two complementary halves and updates each half in turn using the *other*, frozen half as fixed anchors for that sub-step.

.. note::
    ``'redblack'`` requires ``fitting.Nwalker >= 2`` (conventionally even,
    and ``>= 2 * numel(fitting.modelParams)`` in practice); an odd
    ``Nwalker`` produces unequal halves and triggers a warning.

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
     - See :doc:`/advanced/automatic_memory_management` - segments the input into density-balanced, halo-padded chunks fitted sequentially when the full volume would not fit in available VRAM. Applies to ``goodman_weare`` the same way it does to ``askadam.m``.
   * - ``fitting.segmentOverlap``
     -
     - See :doc:`/advanced/automatic_memory_management`
   * - ``fitting.NSegmentUser``
     -
     - See :doc:`/advanced/automatic_memory_management`

See also :ref:`tutorial-mcmc_affineinvariantensemble_tutorial`.
