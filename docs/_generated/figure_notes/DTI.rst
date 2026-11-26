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
     - 12.0 s
     - 0.3767
     - 0.576
     - 0.2274
     - —
   * - mcmc (mean)
     - 22.0 s
     - 0.2034
     - 0.8783
     - -
     - 1.003

askadam (L2) and MCMC agree (medians over the slab, including grey matter and CSF). Free-water elimination removes the CSF partial volume: the tissue MD falls and FA rises, and ``fw`` is high in the ventricles and sulci. Its FA and MD describe the tissue compartment only and are not comparable with single-tensor values.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
