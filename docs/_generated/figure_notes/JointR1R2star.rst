.. list-table:: JointR1R2star · 3 slice(s) · 23518 voxels
   :header-rows: 1

   * - Fit
     - Time
     - R1 (median)
     - R2star (median)
     - M0 (median)
     - R-hat
   * - askadam
     - 7.4 s
     - 0.769
     - 21.02
     - 4815
     - —
   * - mcmc (mean)
     - 24.7 s
     - 0.7844
     - 20.91
     - 4799
     - 1.001

askadam and MCMC agree for R2* and M0; R1 differs by about 2% (the MCMC mean of a skewed posterior). askadam is about 3 times faster here.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
