.. list-table:: MCRMWI · 3 slice(s) · 23518 voxels
   :header-rows: 1

   * - Fit
     - Time
     - MWF (median)
     - R1IEW (median)
     - kIEWM (median)
     - R-hat
   * - askadam
     - 105.2 s
     - 0.04769
     - 0.637
     - 0.9254
     - —
   * - askadam, no exchange (isFitExchange = false)
     - 62.5 s
     - 0.02789
     - 0.757
     - -
     - —
   * - mcmc (mean)
     - 565.8 s
     - 0.05695
     - 0.5287
     - 2.349
     - 2.490

MCR-MWI adds the T1 and exchange information of several flip angles. With the class defaults askadam gives MWF with white-matter contrast (median 0.048). Without exchange (``isFitExchange = false``) MWF is lower (0.028): the exchange term accounts for part of the fast decay that the non-exchanging model attributes to the myelin water. The MCMC chains mix poorly for this model (R-hat 6, many coupled parameters): run several long chains before using MCMC results. Note: before v1.2 the class used askadam's generic ``tol`` of 1e-3, which stops in vivo fits after a few hundred iterations with a flat MWF; the class now sets ``tol = 1e-4`` and ``convergenceValue = 1e-5``.

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
