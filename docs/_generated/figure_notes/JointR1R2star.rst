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

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains of 4×10\ :sup:`4` iterations from the same start, adaptive Metropolis-Hastings); values above 1.01 mean the chains have not converged. The models that did not converge were also checked from dispersed starts (4 chains, ``overdisp`` 0.1), see the text. The figures are short demonstrations on a few slices, not reference results.
