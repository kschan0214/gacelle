.. _mcmc-overview:

mcmc: posterior sampling on the GPU
===================================

``fitting.solver = 'mcmc'`` samples the posterior distribution of each voxel's parameters with Markov chain Monte
Carlo, for all voxels in parallel on the GPU. The likelihood is Gaussian with a noise parameter ``noise`` that is
sampled with the model parameters (it is added as the last parameter of every class); the prior is uniform within the
class bounds. The outputs are posterior summaries (``out.mean``, ``out.std``, ...) and, if requested, the samples.

Algorithms
----------

.. list-table::
   :widths: 22 48 30
   :header-rows: 1

   * - ``fitting.algorithm``
     - How it works
     - Notes
   * - ``'MH'`` (default)
     - Metropolis-Hastings: Gaussian proposals with per-parameter step sizes (from the class ``step``), optionally
       adapted during burn-in (``adaptStepSize``, ``adaptCovariance``).
     - Simple and cheap per iteration. Plain MH mixes poorly with many coupled parameters: enable the adaptation.
   * - ``'ensemble'``
     - Affine-invariant ensemble sampler (Goodman and Weare 2010): ``Nwalker`` walkers per voxel propose moves along
       the lines between walkers; no step sizes to tune.
     - Robust to correlated parameters; memory grows with ``Nwalker`` (the forward model is evaluated for
       ``[Nmeas, Nvoxel, Nwalker]``). ``'GW'`` is accepted as a legacy name.

Options and defaults
--------------------

.. list-table::
   :widths: 24 16 60
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``iteration``
     - 2e5
     - number of iterations per chain
   * - ``burnin``
     - 0.1
     - fraction (< 1) or number (≥ 1) of initial iterations discarded
   * - ``thinning``
     - 20
     - keep every ``thinning``-th sample
   * - ``repetition``
     - 1
     - number of independent chains (≥ 2 for R-hat)
   * - ``metric``
     - ``{'mean', 'std'}``
     - posterior summaries: ``'mean'``, ``'std'``, ``'median'``, ``'iqr'``, ``'mode'`` (histogram of ``Nbin`` = 1001 bins)
   * - ``xStepSize``
     - class ``step``
     - MH proposal standard deviation per parameter
   * - ``StepSize``, ``Nwalker``
     - 2, 50
     - ensemble stretch-move scale and number of walkers
   * - ``startRange``
     - 0.001
     - spread of the ensemble walkers around the start, as a fraction of the parameter range
   * - ``Ensembleupdate``
     - ``'simultaneous'``
     - ensemble update scheme (``'simultaneous'`` or ``'redblack'``)
   * - ``parameterTransform``, ``updateScheme``, ``adaptStepSize``, ``adaptCovariance``, ``overdisp``
     - off
     - opt-in sampler options, R-hat and ESS (:ref:`mcmc-sampler-options`)
   * - ``mcmcClass``
     - ``'mcmc'``
     - ``'mcmc_bayes'``: population and spatial priors, other likelihoods (:ref:`mcmc-bayes`)
   * - ``autoMemManage``, ``NSegmentUser``
     - true, —
     - GPU memory segmentation (:ref:`automatic_memory_management`)

Class defaults (all classes use the generic defaults except where shown; "—" means the generic default):

.. include:: ../_generated/mcmc_class_defaults.rst

Recommended settings
--------------------

The generic defaults (one long chain) are a cheap first look. For posterior summaries you can rely on, run several
chains with adaptation and check convergence:

.. code-block:: matlab

    fitting = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', 2e4, 'burnin', 1e4, ...
                     'repetition', 4, 'overdisp', 0.01, 'parameterTransform', 'sigmoid', ...
                     'adaptStepSize', true, 'adaptCovariance', true, 'metric', {{'mean', 'median', 'std'}});
    out = gpuNODDI(bval, bvec).estimate(data, mask, [], fitting);
    out.diagnostics.rhat          % per parameter; aim for <= 1.01

Outputs
-------

``out.<metric>.<parameter>`` maps for each requested summary, ``out.posterior`` (samples, if kept),
``out.diagnostics`` (R-hat, ESS, acceptance rates; with ``repetition`` ≥ 2 and the sampler options). See
:ref:`output_handling`.

askadam or mcmc?
----------------

askadam gives a point estimate in seconds to minutes and supports spatial regularisation. MCMC is 10–100 times slower
but gives the posterior: uncertainty, correlations between parameters, and an unbiased check of weakly determined
parameters, whose askadam estimates depend on the start and the stopping. The model pages compare the two on the demo
data.
