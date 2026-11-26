.. list-table:: SANDI · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - fs (median)
     - Rs (median)
     - f (median)
     - R-hat
   * - askadam, standard
     - 44.5 s
     - 0.3464
     - 8.052
     - 0.523
     - —
   * - askadam, clinical
     - 17.0 s
     - 0.2397
     - 6.536
     - 0.4064
     - —
   * - mcmc (mean), standard
     - 108.1 s
     - 0.3522
     - 9.182
     - 0.5365
     - 1.034

askadam and MCMC agree for the standard model. The clinical model (``Da`` fixed, ``De`` tied to the fractions, soma diffusivity 2 µm²/ms) gives lower soma fraction and radius: the two models make different assumptions, so their values are not interchangeable. Convergence: R-hat 1.034 with 2 chains of 4×10\ :sup:`4` iterations (shown), 1.021 with 4 chains from dispersed starts and 10\ :sup:`5` iterations, and 1.006 with 3×10\ :sup:`5` iterations (one slice, 26 min): use at least 3×10\ :sup:`5` iterations for SANDI.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains of 4×10\ :sup:`4` iterations from the same start, adaptive Metropolis-Hastings); values above 1.01 mean the chains have not converged. The models that did not converge were also checked from dispersed starts (4 chains, ``overdisp`` 0.1), see the text. The figures are short demonstrations on a few slices, not reference results.
