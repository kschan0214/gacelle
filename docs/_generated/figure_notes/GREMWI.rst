.. list-table:: GREMWI · 3 slice(s) · 23518 voxels
   :header-rows: 1

   * - Fit
     - Time
     - MWF (median)
     - R2sMW (median)
     - R2sIW (median)
     - R-hat
   * - askadam
     - 85.4 s
     - 0.06651
     - 61.63
     - 13.21
     - —
   * - askadam + 3D TV on MWF (lambda 1e-3)
     - 100.1 s
     - 0.06543
     - 61.03
     - 13.1
     - —
   * - mcmc (mean)
     - 144.2 s
     - 0.07188
     - 105.2
     - 14.14
     - 1.471

With one flip angle the multi-pool decay is weakly constrained: the askadam MWF map is noisy, and 3D TV on MWF (``lambda`` 1e-3) gives a cleaner map at almost the same median. On these data the MCMC chains did not converge within the runs tested: R-hat 1.47 with 2 chains of 4×10\ :sup:`4` iterations from the same start, and 3.0 with 4 chains of 10\ :sup:`5` iterations from dispersed starts (``overdisp`` 0.1), the chains settling in different regions. We therefore suggest askadam (optionally with TV, or with the DIMWI options) as the main solver for this model, and MCMC with priors (``mcmc_bayes``) for uncertainty.

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
