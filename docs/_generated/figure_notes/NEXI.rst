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
     - 53.3 s
     - 0.4525
     - 0.006614
     - 2.689
     - 1.013
     - —
   * - mcmc (mean)
     - 112.0 s
     - 0.3704
     - 0.01244
     - 1.839
     - 1.117
     - 1.017

This model is weakly determined at the demo protocol: askadam places ``Da`` close to its upper bound in many voxels, whereas the MCMC posterior mean is about 1.8 µm²/ms, and the exchange rate ``ra`` differs too. For such parameters the askadam estimate depends on the start and the stopping; use MCMC (or a prior, ``regularisationType = 'prior'``) and look at the posterior width. Convergence: R-hat 1.017 with 2 chains of 4×10\ :sup:`4` iterations (shown); 1.009 with 4 chains from dispersed starts and 10\ :sup:`5` iterations (one slice): use at least 10\ :sup:`5` iterations.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains of 4×10\ :sup:`4` iterations from the same start, adaptive Metropolis-Hastings); values above 1.01 mean the chains have not converged. The models that did not converge were also checked from dispersed starts (4 chains, ``overdisp`` 0.1), see the text. The figures are short demonstrations on a few slices, not reference results.
