.. list-table:: AxCaliberSMT · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - a (median)
     - f (median)
     - fcsf (median)
     - R-hat
   * - askadam
     - 62.3 s
     - 1.253
     - 0.3006
     - 0.1333
     - —
   * - askadam + 3D TV
     - 78.7 s
     - 1.276
     - 0.3002
     - 0.1333
     - —
   * - mcmc (mean)
     - 45.9 s
     - 2.449
     - 0.4192
     - 0.1403
     - 1.005

The axon radius is determined only in coherent white matter. Elsewhere the data carry little information on ``a``: askadam stays near its start, and the MCMC posterior mean drifts towards the middle of the prior range (bright grey matter). Report ``a`` in white matter only. The 3D TV at the demo ``lambda`` changes the maps little.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
