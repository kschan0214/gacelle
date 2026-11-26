.. list-table:: DTI · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - FA (median)
     - MD (median)
     - fw (median)
     - R-hat
   * - askadam (L2)
     - 4.5 s
     - 0.2039
     - 0.8772
     - -
     - —
   * - askadam, free water
     - 12.1 s
     - 0.3767
     - 0.576
     - 0.2274
     - —
   * - mcmc (mean)
     - 94.9 s
     - 0.2036
     - 0.8784
     - -
     - 1.000

askadam (L2) and MCMC agree (medians over the slab, including grey matter and CSF); the chains converged (R-hat 1.00). Free-water elimination removes the CSF partial volume: the tissue MD falls and FA rises, and ``fw`` is high in the ventricles and sulci. Its FA and MD describe the tissue compartment only and are not comparable with single-tensor values.

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
