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

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains of 4×10\ :sup:`4` iterations from the same start, adaptive Metropolis-Hastings); values above 1.01 mean the chains have not converged. The models that did not converge were also checked from dispersed starts (4 chains, ``overdisp`` 0.1), see the text. The figures are short demonstrations on a few slices, not reference results.
