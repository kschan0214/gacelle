.. list-table:: MCRMWI · 3 slice(s) · 23518 voxels
   :header-rows: 1

   * - Fit
     - Time
     - MWF (median)
     - R1IEW (median)
     - kIEWM (median)
     - R-hat
   * - askadam, class defaults
     - 18.8 s
     - 0.08127
     - 0.6881
     - 0.8409
     - —
   * - askadam, demo settings
     - 21.8 s
     - 0.04866
     - 0.6385
     - 0.8844
     - —
   * - mcmc (mean)
     - 144.1 s
     - 0.07179
     - 0.6053
     - 0.8375
     - 6.081

With the class defaults askadam stops early on these data (249 iterations) and returns an almost uniform MWF; the settings of the in vivo demo (``initialLearnRate`` 0.01, ``decayRate`` 0, ``convergenceValue`` 1e-5, ``weightPower`` 0.5) run to convergence and give MWF with white-matter contrast (median 0.049). Use the demo settings in vivo and check the iteration count (``out.final.Niteration``). The MCMC chains mix poorly for this model (R-hat 6): run several long chains before using MCMC results.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
