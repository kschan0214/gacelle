.. list-table:: SANDI · 3 slice(s) · 12552 voxels
   :header-rows: 1

   * - Fit
     - Time
     - fs (median)
     - Rs (median)
     - f (median)
     - R-hat
   * - askadam, standard
     - 67.4 s
     - 0.3464
     - 8.052
     - 0.523
     - —
   * - askadam, clinical
     - 36.8 s
     - 0.2397
     - 6.536
     - 0.4064
     - —
   * - mcmc (mean), standard
     - 44.8 s
     - 0.3438
     - 8.986
     - 0.5378
     - 1.070

askadam and MCMC agree for the standard model. The clinical model (``Da`` fixed, ``De`` tied to the fractions, soma diffusivity 2 µm²/ms) gives lower soma fraction and radius: the two models make different assumptions, so their values are not interchangeable.

R-hat: the largest, over the parameters, of the median R-hat in the mask (2 chains); values above 1.01 mean the chains have not converged. The figures are short demonstrations on a few slices, not converged reference results.
