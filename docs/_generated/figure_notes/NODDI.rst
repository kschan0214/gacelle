.. list-table:: NODDI · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - ficvf (median)
     - ODI (median)
     - fiso (median)
     - R-hat
   * - askadam, full signal
     - 9.5 s
     - 0.4571
     - 0.3941
     - 0.08334
     - —
   * - askadam, rotational invariants
     - 10.5 s
     - 0.4588
     - 0.3859
     - 0.08427
     - —
   * - mcmc (mean)
     - 85.6 s
     - 0.4654
     - 0.4152
     - 0.08334
     - 1.003

The full-signal fit, the rotational-invariant fit and MCMC agree. The MCMC posterior mean of ODI is slightly higher, as expected for a posterior mean near a bound. On this small slab both askadam fits take about 10 s; on a whole brain the rotational invariants are about 6 times faster (see Validation).

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
