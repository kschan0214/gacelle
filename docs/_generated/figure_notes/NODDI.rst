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

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains of 4×10\ :sup:`4` iterations from the same start, adaptive Metropolis-Hastings); values above 1.01 mean the chains have not converged. The models that did not converge were also checked from dispersed starts (4 chains, ``overdisp`` 0.1), see the text. The figures are short demonstrations on a few slices, not reference results.
