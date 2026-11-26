.. list-table:: R2star · 3 slice(s) · 23518 voxels
   :header-rows: 1

   * - Fit
     - Time
     - R2star (median)
     - M0 (median)
     - R-hat
   * - askadam
     - 31.7 s
     - 20.43
     - 376.1
     - —
   * - askadam, weighted (isWeighted)
     - 29.4 s
     - 20.39
     - 375.5
     - —
   * - mcmc (mean)
     - 99.2 s
     - 20.52
     - 376.1
     - 1.000

askadam and MCMC agree (median R2* 20.4 and 20.5 1/s) and the MCMC chains converged (R-hat 1.00). Echo weighting (``isWeighted``) changes R2* little here.

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
