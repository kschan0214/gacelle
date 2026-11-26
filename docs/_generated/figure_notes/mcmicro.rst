.. list-table:: mcmicro · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - f (median)
     - D (median)
     - R-hat
   * - askadam
     - 33.5 s
     - 0.3344
     - 1.893
     - —
   * - mcmc (mean)
     - 83.3 s
     - 0.354
     - 2.092
     - 1.000

askadam and MCMC agree within about 6% for ``f``; the MCMC mean of ``D`` is about 10% higher (a posterior mean over a skewed posterior). The chains converged (R-hat 1.00).

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains of 4×10\ :sup:`4` iterations from the same start, adaptive Metropolis-Hastings); values above 1.01 mean the chains have not converged. The models that did not converge were also checked from dispersed starts (4 chains, ``overdisp`` 0.1), see the text. The figures are short demonstrations on a few slices, not reference results.
