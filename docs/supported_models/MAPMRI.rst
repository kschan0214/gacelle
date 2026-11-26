.. _supportedmodels-mapmri:

gpuMAPMRI
=========

gpuMAPMRI fits mean apparent propagator MRI (MAP-MRI): the normalised diffusion signal :math:`E(\mathbf{q})` of multi-shell data at one diffusion time is expanded in 3D Hermite functions, from which the ensemble average propagator and its scalar indices follow analytically:

.. math::

    E(\mathbf{q}) = \sum_{N=0}^{N_{max}} \sum_{n_1 + n_2 + n_3 = N} c_{n_1 n_2 n_3}\, \Phi_{n_1}(q_x, u_x)\, \Phi_{n_2}(q_y, u_y)\, \Phi_{n_3}(q_z, u_z)

with :math:`q` in the frame of the DTI eigenvectors and the scales :math:`u = \sqrt{2 \tau \lambda}` from the DTI eigenvalues (``basis = 'anisotropic'``, default; Özarslan et al. 2013), or a single scale and a spherical-harmonic angular part (``basis = 'isotropic'``; Fick et al. 2016). :math:`\tau = \Delta - \delta/3` and :math:`q = \sqrt{b/\tau}/(2\pi)`. A Laplacian regulariser :math:`\lambda\, \mathbf{c}^T \mathbf{L} \mathbf{c}` (Fick et al. 2016) controls the smoothness of the fitted signal; its weight is fixed or chosen per voxel by generalised cross-validation (GCV).

Indices (``out.<estimate>.derived``):

* **RTOP**, **RTAP**, **RTPP**: return-to-origin, -axis and -plane probabilities (1/µm³, 1/µm², 1/µm);
* **MSD**: mean squared displacement (µm²); **QIV**: q-space inverse variance (µm⁵);
* **NG**, **NGpar**, **NGperp**: non-Gaussianity, parallel and perpendicular to the first DTI eigenvector (anisotropic basis).

The basis, Laplacian, GCV and index formulas are translated from DIPY's ``dipy/reconst/mapmri.py`` (version 1.8.0, BSD licence, notice in ``MAPMRI/gpuMAPMRI.m``) and reproduce DIPY to floating-point precision (see Validation). Units: GACELLE uses µm and ms; DIPY reports mm-based units (GACELLE = DIPY × 1e-9 for RTOP, 1e-6 for RTAP, 1e-3 for RTPP, 1e6 for MSD, 1e15 for QIV). The Laplacian is computed with :math:`u` in mm, so that :math:`\lambda` has the same meaning as in DIPY and Fick et al. (e.g. 0.2).

References:

* `Özarslan, E., Koay, C.G., Shepherd, T.M., Komlosh, M.E., İrfanoğlu, M.O., Pierpaoli, C., Basser, P.J., 2013. Mean apparent propagator (MAP) MRI: a novel diffusion imaging method for mapping tissue microstructure. NeuroImage 78, 16-32. <https://doi.org/10.1016/j.neuroimage.2013.04.016>`_
* `Fick, R.H.J., Wassermann, D., Caruyer, E., Deriche, R., 2016. MAPL: Tissue microstructure estimation using Laplacian-regularized MAP-MRI and its application to HCP data. NeuroImage 134, 365-385. <https://doi.org/10.1016/j.neuroimage.2016.03.046>`_
* `Garyfallidis, E., et al., 2014. Dipy, a library for the analysis of diffusion MRI data. Front Neuroinform 8, 8. <https://doi.org/10.3389/fninf.2014.00008>`_

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - multi-shell diffusion at one diffusion time ``[x,y,z,Nvol]``
   * - Fitted parameters
     - Hermite coefficients (50 at radial order 6); indices RTOP, RTAP, RTPP, MSD, QIV, NG
   * - Solvers
     - lsq, admm (positivity), askadam, mcmc
   * - askadam defaults
     - ``initialLearnRate`` 0.001, ``decayRate`` 0, ``parameterTransform`` ``'linear'``, loss ``'L2'``, start ``'prior'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``MAPMRI/demo_gpuMAPMRI_invivo.m``, ``MAPMRI/demo_noise_propagation.m``

Usage
^^^^^
.. code-block:: matlab

    % b in ms/um2 (1000 s/mm2 = 1), Delta and delta in ms; one diffusion time
    obj = gpuMAPMRI(bval, bvec, Delta, delta);
    fitting = struct('solver', 'askadam');                 % or 'mcmc', 'lsq', 'admm'
    out = obj.estimate(dwi, mask, [], fitting);
    rtop = out.final.derived.RTOP;                          % 1/um3

Model parameters
^^^^^^^^^^^^^^^^
The parameters are the coefficients ``c1`` ... ``cNc`` of the signal normalised by the mean b = 0 signal (50 at the default radial order 6, both bases), plus ``noise`` for MCMC. After the fit the coefficients of each estimate are normalised so that :math:`E(0) = 1`, and ``S0`` (:math:`E(0)` before the normalisation, in data units) is returned with them. The DTI step that sets the frame and the scales (a weighted log-linear fit as DIPY's ``TensorModel`` with the ``'WLS'`` method, all b-values by default) runs once for the volume before the solver.

Options
^^^^^^^
.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Input
     - Description
   * - bval, bvec, Delta, delta
     - b-values [ms/µm²], gradient directions [Nb,3] or [3,Nb], one diffusion time Δ and gradient duration δ [ms]
   * - data, mask
     - 4D DWI [x,y,z,Nb] (one volume per b-value) and 3D mask
   * - fitting.solver
     - ``'askadam'`` (default) | ``'mcmc'`` (``'MH'`` with adaptive step size and covariance by default, ``'ensemble'``; ``fitting.mcmcClass = 'mcmc_bayes'``) | ``'lsq'`` (closed-form regularised least squares) | ``'admm'`` (least squares with the exact positivity constraint)
   * - fitting.radialOrder
     - even radial order, default 6
   * - fitting.basis
     - ``'anisotropic'`` (default) | ``'isotropic'``
   * - fitting.laplacianWeight
     - ``'gcv'`` (default; per voxel, bounded in [1e-5, 10]) | scalar (0 = no regularisation)
   * - fitting.start
     - ``'prior'`` (default: the regularised least-squares solution) | ``'admm'`` (default with ``fitting.positivity``) | ``'default'``
   * - fitting.compressData, fitting.whiten
     - (askadam, L2) exact compression of the data to :math:`N_c` rows per voxel (default ``true``) and whitened coefficients (default ``true``; switched off with askadam's spatial TV); see Solvers
   * - fitting.posGridType, .posGrid, .posRadius
     - (admm, askadam positivity) grid on which :math:`P(\mathbf{r}) \ge -0.1` mm⁻³ is imposed: ``'dipy'`` (default, 15 points per axis) | ``'scaled'`` (31 points per axis, radius 2); see Positivity
   * - fitting.admmIteration, .admmRho, .admmE0
     - (admm) iterations (default 1000), step parameter (default 1), :math:`E(0) = 1` equality (default ``true``, as DIPY); see Positivity
   * - fitting.positivity, .posWeight
     - (askadam, experimental) penalty on negative propagator values, weight 100; see Positivity
   * - fitting.dtiBmax, fitting.eigenvalueThreshold
     - b-values used for the DTI step (default Inf, as DIPY) and the lower clip of the DTI eigenvalues (default 0.1 µm²/ms)

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Output
     - Description
   * - out.<estimate>.c1 ... cNc, .S0
     - coefficients normalised to :math:`E(0) = 1` and S0 in data units, for each estimate (``final``/``min`` for askadam, lsq, admm; the requested metrics for mcmc)
   * - out.<estimate>.derived
     - RTOP, RTAP, RTPP, MSD, QIV (both bases); NG, NGpar, NGperp (anisotropic)
   * - out.lambda, out.mu, out.V1, out.dti
     - Laplacian weight used, scales [µm], first DTI eigenvector, FA and MD of the DTI step
   * - out.mask, out.signalScale
     - final mask, mean b = 0 signal used for the normalisation

Solvers
^^^^^^^
* ``'lsq'``: the closed-form solution :math:`\mathbf{c} = (\mathbf{M}^T\mathbf{M} + \lambda \mathbf{L})^{-1}\mathbf{M}^T \mathbf{y}`, batched on the GPU; also the starting point of the other solvers.
* ``'askadam'``: the regulariser enters as :math:`N_c` pseudo-measurements :math:`\sqrt{\lambda}\, \mathbf{L}^{1/2} \mathbf{c} = 0` appended to the data, so the L2 loss is exactly :math:`\|\mathbf{M}\mathbf{c} - \mathbf{y}\|^2 + \lambda\, \mathbf{c}^T\mathbf{L}\mathbf{c}`. Two exact rewrites make it fast: ``compressData`` replaces the data by :math:`\mathbf{R}\mathbf{c} = \mathbf{z}` with :math:`\mathbf{R}^T\mathbf{R} = \mathbf{M}^T\mathbf{M} + \lambda\mathbf{L}` (:math:`N_c + 1` rows per voxel instead of :math:`N_b + N_c`; 3.8x faster on a 53 k-voxel slab), and ``whiten`` optimises :math:`\mathbf{w} = \mathbf{R}\mathbf{c}`, for which the data term is perfectly conditioned (6-26 iterations instead of 126-304; 20 s instead of 64 s on the slab). Without other terms askadam reaches the least-squares solution; its use is adding user-defined regularisation (e.g. askadam's spatial TV, ``fitting.lambda``, which acts on the coefficients and turns ``whiten`` off).
* ``'mcmc'``: with the same pseudo-measurements the Gaussian likelihood includes the Gaussian prior :math:`\exp(-\lambda\, \mathbf{c}^T\mathbf{L}\mathbf{c} / 2\sigma^2)`. With 50 coefficients updated jointly the plain Metropolis-Hastings sampler does not move (posterior SD about 1e-6 in a test), so ``'MH'`` uses ``adaptStepSize`` and ``adaptCovariance`` by default (posterior SD about 5e-3); ``'ensemble'`` also mixes.
* ``'admm'``: the positivity-constrained problem of DIPY (propagator :math:`\ge -0.1` mm⁻³ on the grid, :math:`E(0) = 1`), solved by a batched alternating direction method of multipliers; see Positivity.

Positivity
^^^^^^^^^^
The truncated Hermite expansion can give a propagator with negative values. DIPY's positivity constraint imposes :math:`P(\mathbf{r}) \ge -0.1` mm⁻³ on a grid of points together with :math:`E(0) = 1`. In GACELLE this is ``solver = 'admm'``; its defaults reproduce DIPY.

.. list-table:: Options (defaults first)
   :widths: 25 75
   :header-rows: 1

   * - Option
     - Effect
   * - ``posGridType = 'dipy'``
     - DIPY's grid: a ball of radius :math:`\sqrt{5}\, u_{max}` with ``posGrid`` 15 points per axis (784 points), in the DTI frame of each voxel; one constraint matrix per voxel. Reproduces DIPY (below).
   * - ``posGridType = 'scaled'``
     - a ball of radius :math:`\sqrt{5}\,` ``posRadius`` (2) in units of each voxel's :math:`u` along each axis, ``posGrid`` 31 (about 7000 points); one matrix for all voxels. On a dense reference grid about 10x fewer negative propagator values remain than with DIPY's grid, but RTOP and RTAP in white-matter tracts differ from DIPY by up to 5-10% (where positivity acts, see the figure), and admm is slower (more points): 14 s vs 8.6 s for one slice.
   * - ``admmIteration = 1000``
     - with 300 iterations about 9% of the voxels (white matter) differed from DIPY by more than 2%; with 1000, 0.2%; with 3000, 0.1% (2.3x slower).
   * - ``admmE0 = true``
     - the equality :math:`E(0) = 1` (DIPY). ``false``: positivity only; :math:`E(0)` is free and normalised after the fit, as for ``'lsq'`` and askadam. It lowers RTOP/RTAP by about 4-5% and raises MSD by about 3% everywhere, without anatomical pattern.
   * - ``fitting.positivity = true`` with ``'askadam'``
     - experimental: a quadratic penalty (weight ``posWeight``, 100) on the grid, started from the admm solution. On one slice it held positivity as well as admm, but on larger volumes it ran to the iteration limit (37 min for 53 k voxels vs 56 s for admm) and gave speckled maps; higher weights, whitening or imposing :math:`E(0) = 1` did not make it converge reliably. Use ``'admm'`` for positivity.

.. image:: ../getting_started/_images/mapmri_options.png
   :width: 100%

All options on one in vivo slice (4185 voxels), with the run time of each. Script: ``tests/validation/mapmri/mapmri_options_figure.m`` (DIPY column: ``dipy_mapmri_slice.py``). Rows 2, 4 and 6: difference to DIPY's positivity-constrained fit (±10%).

* **lsq and askadam** (no positivity): RTOP and RTAP differ from DIPY's positivity fit with an anatomical pattern, lower in white-matter tracts (blue) and higher elsewhere; the RTOP and RTAP maps show dark spots in white matter (negative propagator lobes). askadam reaches the least-squares solution.
* **admm (default)**: indistinguishable from DIPY, 7 s instead of 21 min.
* **admm, scaled grid**: differences of ±5-10% confined to white-matter tracts (corpus callosum), where the grid decides which negative lobes are removed.
* **admm, E(0) free** and **askadam + positivity** (which also leaves E(0) free): a uniform shift (RTOP and RTAP higher, MSD lower), without the white-matter pattern of the unconstrained fits. On this slice askadam + positivity converged (99 s, including its admm start); on larger volumes it did not (see the table above).

**Effect of positivity.** In white-matter tracts positivity raises RTOP and RTAP: in the voxels with the highest RTAP (top quartile) by 14-15% (median) and by about 40% at the 90th percentile, relative to the least-squares fit; MSD changes by less than 1%. Elsewhere the indices barely change. :math:`E(0) = 1` adds a uniform shift (RTOP -5%, MSD +3%). On a phantom with analytic truth (two crossing tensors and free water), positivity alone lowered the MSD error by 1-5 percentage points (most at low SNR) and did not worsen RTOP; :math:`E(0) = 1` traded RTOP accuracy for MSD accuracy. All variants had a systematic -7 to -14% bias in RTOP and MSD from the truncation at order 6 and the Laplacian smoothing.

.. image:: ../getting_started/_images/mapmri_positivity_effect.png
   :width: 100%

One in vivo slice: RTOP, RTAP and MSD from the least-squares fit, with :math:`E(0) = 1` and positivity (DIPY), :math:`E(0) = 1` only, and positivity only; second rows: ratio to least squares - 1.

**admm vs DIPY.** On one in vivo slice (4185 voxels, weight by GCV), ``'admm'`` with the defaults matched DIPY's cvxpy solution to 1e-5 (median) and 1e-3 (P95) for RTOP and RTAP, in 8.6 s against 1277 s for DIPY. The figure shows the remaining difference at 300 and 1000 iterations and with the ``'scaled'`` grid.

.. image:: ../getting_started/_images/mapmri_admm_vs_dipy.png
   :width: 100%

Validation
^^^^^^^^^^
Against DIPY 1.8.0 ``MapmriModel`` (radial order 6), ds006181 sub-01 at Δ = 13 ms (δ = 6 ms; b = 0 and 8 shells up to 6 ms/µm², 426 volumes) and a phantom on the same protocol (2000 voxels, two crossing Gaussian tensors and free water, b = 0 SNR 30), solver ``'lsq'``:

.. list-table::
   :widths: 28 36 18 18
   :header-rows: 1

   * - Basis, weight
     - Index difference to DIPY (worst index; median / P95, relative)
     - GACELLE (4185 voxels)
     - DIPY
   * - anisotropic, 0.2
     - 2e-8 / 6e-8
     - 0.1 s
     - 19 s
   * - anisotropic, GCV
     - 7e-7 / 3e-5 (same weights)
     - 0.8 s
     - 100 s
   * - isotropic, 0.2
     - 2e-8 / 6e-8
     - 0.2 s
     - 5 s
   * - isotropic, GCV
     - 6e-7 / 2e-5 (same weights)
     - 0.9 s
     - 83 s

All indices correlate with DIPY at r = 1.000000. On the phantom (100 voxels, weight 0.2) ``'askadam'`` reached the least-squares solution to about 1e-5, ``'admm'`` reproduced DIPY's positivity-constrained fit (cvxpy) to about 3e-5 in 0.7 s (DIPY 20 s), and the ``'mcmc'`` posterior mean was within about 1% of the least-squares solution (sampling). A single Gaussian tensor without regularisation is reproduced exactly (RTOP, MSD analytic; NG = 0).

Examples
^^^^^^^^
Example script for in vivo data (public demo data ds006181, Δ = 13 ms):

.. literalinclude:: ../../MAPMRI/demo_gpuMAPMRI_invivo.m
    :language: matlab
