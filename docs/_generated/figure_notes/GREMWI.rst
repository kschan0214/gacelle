.. list-table:: GREMWI · 3 slice(s) · 23518 voxels
   :header-rows: 1

   * - Fit
     - Time
     - MWF (median)
     - R2sMW (median)
     - R2sIW (median)
     - R-hat
   * - askadam
     - 80.8 s
     - 0.06651
     - 61.63
     - 13.21
     - —
   * - mcmc (mean)
     - 36.2 s
     - 0.07838
     - 95.94
     - 13.77
     - 1.946

Myelin water imaging from one flip angle is weakly determined and noisy: askadam and MCMC agree roughly for MWF (median 0.067 and 0.078), but R2* of the myelin water differs and the MCMC chains have not converged (R-hat 1.95). Treat MWF as the robust output; use longer MCMC runs, the DIMWI options or spatial regularisation for cleaner maps.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
