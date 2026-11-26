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
     - 10.2 s
     - 0.4588
     - 0.3859
     - 0.08427
     - —
   * - mcmc (mean)
     - 350.3 s
     - 0.4658
     - 0.4166
     - 0.08355
     - 1.001
   * - UCL NODDI toolbox (CPU, 24 workers)
     - 1494.8 s
     - 0.4593
     - 0.4059
     - 0.08674
     - —

The full-signal fit, the rotational-invariant fit, MCMC and the UCL NODDI toolbox agree (median ficvf 0.457, 0.459, 0.466 and 0.459). The UCL toolbox took 1495 s on 24 CPU workers for these three slices, gpuNODDI 10 s. The MCMC posterior mean of ODI is slightly higher, as expected for a posterior mean near a bound; the chains converged (R-hat 1.00).

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
