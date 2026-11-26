.. list-table:: mcmicro · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - f (median)
     - D (median)
     - R-hat
   * - askadam
     - 33.5 s
     - 0.3344
     - 1.893
     - —
   * - mcmc (mean)
     - 83.3 s
     - 0.354
     - 2.092
     - 1.000

askadam and MCMC agree within about 6% for ``f``; the MCMC mean of ``D`` is about 10% higher (a posterior mean over a skewed posterior). The chains converged (R-hat 1.00).

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
