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

askadam and MCMC agree for the standard model. The clinical model (``Da`` fixed, ``De`` tied to the fractions, soma diffusivity 2 µm²/ms) gives lower soma fraction and radius: the two models make different assumptions, so their values are not interchangeable. At this protocol the data constrain ``Da`` and ``De`` of the standard model only weakly (posterior SD 0.27 and 0.25 of their ranges, close to the uniform prior) and ``Rs`` moderately (SD about 2.5 µm), so the MCMC chains mix slowly. Convergence check (one slice, 4 chains of 10\ :sup:`5` iterations, ``overdisp`` 0.5): for the standard model 70% of the voxels had R-hat above 1.01 for ``Rs`` (22% above 1.1); for the clinical model, which fixes ``Da`` and ties ``De``, 33% (3.6% above 1.1), with chain means that agree much better. For MCMC with the standard model, use long chains (≥ 3×10\ :sup:`5` iterations), check the per-voxel R-hat (see :ref:`mcmc-convergence`) and report ``Rs`` with its posterior width; the clinical model is easier to sample.

R-hat in the table: the largest, over the parameters, of the median R-hat in the mask, for 2 chains of 4×10\ :sup:`4` iterations started from the same point (adaptive Metropolis-Hastings). This summary is optimistic: chains from the same start can agree before they have mixed, and a median hides the voxels that have not converged. See :ref:`mcmc-convergence` for a more complete check. The figures are short demonstrations on a few slices, not reference results.
