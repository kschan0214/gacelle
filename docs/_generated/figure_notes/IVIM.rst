.. list-table:: IVIM · 3 slice(s) · 7437 voxels
   :header-rows: 1

   * - Fit
     - Time
     - f (median)
     - D (median)
     - Dstar (median)
     - R-hat
   * - askadam
     - 29.2 s
     - 0.1072
     - 0.711
     - 7.199
     - —
   * - mcmc (median)
     - 97.1 s
     - 0.07479
     - 0.7454
     - 23.25
     - 1.002
   * - mcmc_bayes, hier. f, D (median)
     - 307.0 s
     - 0.05752
     - 0.7667
     - 24.74
     - 1.000

Three central slices of the OSIPI brain data (grey and white matter masks of the data set; trace-weighted signal of 15 b-values, 0-1000 s/mm²). The posterior median is shown for MCMC (the ``f`` posterior is right-skewed), and MCMC uses the default ``D* >= 3`` µm²/ms. ``mcmc_bayes`` puts a hierarchical prior on ``f`` and ``D`` with one population per tissue (grey, white matter). ``D`` agrees between the fits; ``f`` is highest with askadam and lowest with the hierarchical prior, and ``D*`` is much lower with askadam (see :ref:`ivim-choosing-solver`). A comparison with OSIPI's fits is in the benchmark section above.

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
