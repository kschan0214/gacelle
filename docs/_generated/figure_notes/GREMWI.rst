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

Myelin water imaging from one flip angle is weakly determined: the askadam MWF map is noisy, and 3D TV on MWF (``lambda`` 1e-3) gives a cleaner map at almost the same median. **MCMC does not converge for this model**: R-hat 1.47 with 2 chains of 4×10\ :sup:`4` iterations, and 3.0 with 4 chains from dispersed starts (``overdisp`` 0.1, 10\ :sup:`5` iterations; the chains settle in different modes). Use askadam (optionally with TV) as the main solver; treat MCMC results for this model as exploratory.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains of 4×10\ :sup:`4` iterations from the same start, adaptive Metropolis-Hastings); values above 1.01 mean the chains have not converged. The models that did not converge were also checked from dispersed starts (4 chains, ``overdisp`` 0.1), see the text. The figures are short demonstrations on a few slices, not reference results.
