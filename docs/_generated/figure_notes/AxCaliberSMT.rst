.. list-table:: AxCaliberSMT · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - a (median)
     - f (median)
     - fcsf (median)
     - R-hat
   * - askadam
     - 41.7 s
     - 1.253
     - 0.3006
     - 0.1333
     - —
   * - askadam + 3D TV
     - 58.6 s
     - 1.276
     - 0.3002
     - 0.1333
     - —
   * - mcmc (mean)
     - 106.3 s
     - 2.453
     - 0.4188
     - 0.1401
     - 1.002

The axon radius is determined only in coherent white matter. Elsewhere the data carry little information on ``a``: askadam stays near its start, and the MCMC posterior mean drifts towards the middle of the prior range (bright grey matter); the chains themselves converged (R-hat 1.00), so this is the width of the posterior, not a sampling problem. Report ``a`` in white matter only. The 3D TV at the demo ``lambda`` changes the maps little.

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
