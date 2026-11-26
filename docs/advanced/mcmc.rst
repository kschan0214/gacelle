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

.. _mcmc-convergence:

Checking convergence
--------------------

R-hat compares the variation within each chain with the variation between chains; values close to 1 (≤ 1.01) mean
the chains agree. A few practices make the check informative:

* **Start the chains apart.** With ``overdisp`` > 0 each additional chain starts from a perturbed point
  (``u0 + overdisp·W·randn`` in the transformed parameter space). Chains that start from the same point can agree
  simply because they have not moved far, which makes R-hat look better than the mixing is. A value of 0.1–0.5 is a
  reasonable range; compare the results of two settings.
* **Look at all voxels, not a summary.** ``out.diagnostics.rhat.<parameter>`` is a map. Report the fraction of voxels
  with R-hat above 1.01 (and above 1.1) per parameter; a median over the mask can be close to 1 while a large share of
  voxels has not converged.
* **Compare the posterior width with the prior range.** With uniform priors, a posterior standard deviation close to
  0.29 of the parameter range (the SD of a uniform distribution) means the data constrain that parameter only weakly at
  this protocol and SNR. The sampler then moves slowly along that direction, and the posterior mean stays close to the
  middle of the range. This is a property of the data and the model at the given protocol, not a fault of the sampler,
  and longer chains reduce but do not remove it.
* **What helps:** more iterations; fixing or tying parameters that the protocol cannot inform (e.g. the clinical
  SANDI option, which fixes ``Da`` and ties ``De`` to the volume fractions); population or tissue-label priors with
  ``mcmc_bayes``; or a point estimate with askadam, reported with its limitations.

Example, the demo data at the protocol of each model (one slice, 4 chains of 10\ :sup:`5` iterations,
``overdisp`` 0.5): for SANDI, 70% of the voxels had R-hat above 1.01 for ``Rs`` and 68% for ``De``, and the posterior
SD of ``Da`` and ``De`` was 0.27 and 0.25 of their ranges; for NEXI, 56% of the voxels were above 1.01 for ``Da``
(posterior SD 0.25 of its range), whereas ``De`` and ``fa`` were well constrained (0.06 and 0.11). The model pages give
the results for each model.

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
