.. list-table:: R2star · 3 slice(s) · 23518 voxels
   :header-rows: 1

   * - Fit
     - Time
     - R2star (median)
     - M0 (median)
     - R-hat
   * - askadam
     - 34.8 s
     - 20.43
     - 376.1
     - —
   * - askadam, weighted (isWeighted)
     - 28.9 s
     - 20.39
     - 375.5
     - —
   * - mcmc (mean)
     - 22.4 s
     - 20.52
     - 376.2
     - 1.001

askadam and MCMC agree (median R2* 20.4 and 20.5 1/s) and the MCMC chains converged (R-hat 1.00). Echo weighting (``isWeighted``) changes R2* little here.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
