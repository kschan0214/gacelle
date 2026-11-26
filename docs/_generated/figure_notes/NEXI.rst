.. list-table:: NEXI · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - fa (median)
     - ra (median)
     - Da (median)
     - De (median)
     - tex (median)
     - R-hat
   * - askadam
     - 75.7 s
     - 0.4525
     - 0.006614
     - 2.689
     - 1.013
     - 53.62
     - —
   * - askadam, ricianmean
     - 82.5 s
     - 0.4519
     - 0.009726
     - 2.733
     - 0.9974
     - 44.91
     - —
   * - mcmc (mean)
     - 131.6 s
     - 0.3704
     - 0.01244
     - 1.839
     - 1.117
     - 60.91
     - 1.017

This model is weakly determined at the demo protocol: askadam places ``Da`` close to its upper bound in many voxels, whereas the MCMC posterior mean is about 1.8 µm²/ms. With the Rician-mean noise model (noise map from MP-PCA on the b = 0 volumes) the median ``tex`` in grey matter is about 25 ms, against 37 ms without it; in white matter 66 against 61 ms. For weakly determined parameters the askadam estimate depends on the start and the stopping; with MCMC look at the posterior width. Convergence: R-hat 1.017 with 2 chains of 4×10\ :sup:`4` iterations (shown); 1.009 with 4 chains from dispersed starts and 10\ :sup:`5` iterations (one slice): use at least 10\ :sup:`5` iterations.

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
