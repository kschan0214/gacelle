.. list-table:: JointR1R2star · 3 slice(s) · 23518 voxels
   :header-rows: 1

   * - Fit
     - Time
     - R1 (median)
     - R2star (median)
     - M0 (median)
     - R-hat
   * - askadam
     - 7.9 s
     - 0.769
     - 21.02
     - 4815
     - —
   * - mcmc (mean)
     - 107.8 s
     - 0.7846
     - 20.91
     - 4799
     - 1.000

askadam and MCMC agree for R2* and M0; R1 differs by about 2% (the MCMC mean of a skewed posterior). The chains converged (R-hat 1.00).

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
