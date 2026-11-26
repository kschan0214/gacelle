.. list-table:: NEXI · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - fa (median)
     - ra (median)
     - Da (median)
     - De (median)
     - R-hat
   * - askadam
     - 72.5 s
     - 0.4525
     - 0.006614
     - 2.689
     - 1.013
     - —
   * - mcmc (mean)
     - 45.7 s
     - 0.3726
     - 0.01027
     - 1.872
     - 1.114
     - 1.025

This model is weakly determined at the demo protocol: askadam places ``Da`` close to its upper bound in many voxels, whereas the MCMC posterior mean is about 1.9 µm²/ms, and the exchange rate ``ra`` differs too. For such parameters the askadam estimate depends on the start and the stopping; use MCMC (or a prior, ``regularisationType = 'prior'``) and look at the posterior width.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
