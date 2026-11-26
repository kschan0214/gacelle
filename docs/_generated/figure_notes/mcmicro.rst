.. list-table:: mcmicro · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - f (median)
     - D (median)
     - R-hat
   * - askadam
     - 53.9 s
     - 0.3344
     - 1.893
     - —
   * - mcmc (mean)
     - 37.8 s
     - 0.3542
     - 2.095
     - 1.003

askadam and MCMC agree within about 6% for ``f``; the MCMC mean of ``D`` is about 10% higher (a posterior mean over a skewed posterior).

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
