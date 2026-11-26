.. _supportedmodels-noddi:

gpuNODDI
========

gpuNODDI fits the neurite orientation dispersion and density imaging (NODDI) model with a Watson orientation distribution to multi-shell diffusion MRI:

.. math::

    S = S_0 \left[ (1-f_{iso}) \left( f_{icvf}\, E_{ic} + (1-f_{icvf})\, E_{ec} \right) + f_{iso}\, e^{-b\, d_{iso}} \right]

* :math:`E_{ic}`: sticks with diffusivity :math:`d_\parallel` dispersed by a Watson distribution about the mean fibre direction :math:`(\theta, \phi)` with concentration :math:`\kappa`; ODI = (2/π) atan(1/κ);
* :math:`E_{ec}`: the extra-neurite space, a tensor averaged over the same Watson distribution, with parallel diffusivity :math:`d_\parallel` and perpendicular diffusivity :math:`d_\parallel (1 - f_{icvf})` (tortuosity);
* free water with diffusivity :math:`d_{iso}`.

As in the original NODDI, :math:`d_\parallel` = 1.7 and :math:`d_{iso}` = 3.0 µm²/ms are fixed (constructor options ``'dpar'``, ``'diso'``). b-values are in ms/µm² (1000 s/mm² = 1 ms/µm²); the b-vectors are in the image (voxel-axis) frame of the data, e.g. FSL bvecs. The dispersed sticks are computed exactly per Legendre order up to l = 16 (Watson moments by Gauss-Legendre quadrature), using only operations that askadam can differentiate, so the same forward model serves askadam and mcmc.

Two signal types are available (``fitting.signalType``):

* ``'full'`` (default): the signal itself, with S0 and the fibre direction (θ, φ) estimated per voxel;
* ``'rotinv'``: the rotational invariants of order 0 and 2 of each shell, computed by ``estimate`` (normalised by the mean b = 0 signal, as ``DWIutility.Sl``). No fibre direction is estimated (fewer parameters, 2-3 times faster). The order-0 invariant is the spherical mean; the dispersion (ODI) comes from the order-2 invariant, since the spherical mean alone does not depend on the orientation distribution. The tissue model is the same as for ``'full'``.

Reference: `Zhang, H., Schneider, T., Wheeler-Kingshott, C.A., Alexander, D.C., 2012. NODDI: practical in vivo neurite orientation dispersion and density imaging of the human brain. NeuroImage 61, 1000-1016. <https://doi.org/10.1016/j.neuroimage.2012.03.072>`_

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - multi-shell diffusion ``[x,y,z,Nvol]``
   * - Fitted parameters
     - ``S0``, ``ficvf``, ``fiso``, ``ODI``, fibre direction ``theta``, ``phi`` (rad)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.03, ``decayRate`` 0, ``parameterTransform`` ``'linear'``, loss ``'L1'``, start ``'prior'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``NODDI/demo_gpuNODDI_invivo.m``, ``NODDI/demo_noise_propagation.m``

Usage
^^^^^
.. code-block::

    obj = gpuNODDI(b, bvec);
    [out] = obj.estimate( data, mask, extraData, fitting, pars0);

    fitting.signalType = 'rotinv';          % rotational invariants instead of the full signal
    [out] = gpuNODDI(b, bvec).estimate( data, mask, [], fitting);

Model parameters
^^^^^^^^^^^^^^^^
.. literalinclude:: ../../NODDI/gpuNODDI.m
    :language: matlab
    :lines: 8-16,25-29

Bounds, default start and MCMC step of each parameter (amplitude parameters relative to the data scale):

.. include:: ../_generated/params_gpuNODDI.rst

Options
^^^^^^^
``obj = gpuNODDI(b, bvec[, 'dpar', 1.7, 'diso', 3.0, 'shellTol', 0.05]);``

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Input
     - Description
   * - b
     - b-value of each volume of 'data', same order [ms/um2]
   * - bvec
     - gradient directions [3,Nb] (or [Nb,3]) in the image frame of 'data'
   * - 'dpar', 'diso'
     - fixed diffusivities [um2/ms], default 1.7 and 3.0
   * - 'shellTol'
     - b-values within shellTol [ms/um2] form one shell ('rotinv'), default 0.05

``[out] = obj.estimate( data, mask, extraData, fitting, pars0);``

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Input
     - Description
   * - data
     - 4D DWI, [x,y,z,dwi], one volume per entry of b; real-valued (magnitude, or phase-corrected real)
   * - mask
     - 3D mask, [x,y,z]
   * - extraData
     - Not used, kept for the common interface ([] is fine); ``.noiseSigma`` / ``.priorLabels`` for ``mcmc_bayes``
   * - fitting.solver
     - Solver used for estimation, 'askadam' (default) | 'mcmc'
   * - fitting.signalType
     - 'full' (default) | 'rotinv' (needs b = 0 volumes and at least 6 directions per shell)
   * - fitting.start
     - 'prior' (default): grid search over ficvf, ODI, fiso (least squares), and for 'full' the fibre direction of a log-linear DTI fit (b <= 1.5 ms/um2); 'default' | 1xM parameters array
   * - fitting.priorGrid
     - (``'full'``, start ``'prior'``) signal used by the grid search: ``'rotinv'`` (default; the order-0 and order-2 invariants of each shell, one forward call for the whole grid, with the fibre direction from the DTI fit) | ``'full'`` (the signal with each voxel's DTI direction). On ds006181 (13 slices) the ``'rotinv'`` grid took 6.8 s instead of 60 s and the final maps were the same (median difference <= 0.0002); it falls back to ``'full'`` without b = 0 volumes or with fewer than 6 directions in a shell
   * - fitting.lossFunction
     - askadam data term, 'L1' (askadam default) | 'L2' (least squares; recommended)
   * - fitting.rotinvWeights
     - ('rotinv') 'inverseVariance' (default) | 'uniform'; see the note on the rotational invariants
   * - extraData.noiseSigma
     - ('rotinv', askadam) noise SD of one DWI in data units, scalar or [x,y,z]: models the noise floor of the order-2 invariants (see below); for ``mcmc_bayes`` as in :ref:`mcmc-bayes`
   * - pars0
     - Structure array of starting points, one field per model parameter, same spatial size as 'data' (Optional)

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Output
     - Description
   * - out.final / out.median, out.mean, ...
     - Parameter maps (askadam / mcmc): ficvf (NDI), fiso, ODI; 'full' also S0, theta, phi
   * - out.<estimate>.kappa, out.<estimate>.fibreDir
     - Watson concentration and ('full') the mean fibre direction [x,y,z,3] of each point estimate
   * - out.invariants, out.shell
     - ('rotinv') the fitted invariants [x,y,z,2K] (order 0 of the K shells, then order 2) and the shell b-values
   * - out.signalScale, out.mask
     - Mean b = 0 signal used to normalise the data; final signal mask

.. note::
   askadam defaults of gpuNODDI that differ from askadam's own: ``parameterTransform = 'linear'`` (rescale to [0, 1] and clamp), ``tol = 0`` and ``convergenceGradTol = 0``. With askadam's ``'sigmoid'`` transform the gradient vanishes near a bound, so a fraction whose value is near 0 (often fiso) moves very slowly: on a phantom it raised the RMSE of ficvf and fiso about 2-fold. The two absolute stopping thresholds are larger than the normalised L2 loss (about σ², σ the noise relative to the b = 0 signal) and its gradient, and stopped the fit early. The grid-search starting points are kept at least 2% of the range inside the bounds.

.. note::
   Rotational invariants ('rotinv'). For each shell the invariants :math:`F_l = \|c_l\| / \sqrt{4\pi(2l+1)}` (l = 0, 2) are computed from real spherical harmonics fitted up to an even order L <= 8, with at most half as many coefficients as directions and a condition number below 10. With white noise σ per DWI (relative to the b = 0 signal) the coefficients have covariance :math:`\sigma^2 (Y^T Y)^{-1}`, and at high SNR

   .. math::

      \mathrm{Var}(F_l) = \sigma^2 \left[ \frac{\overline{[(Y^TY)^{-1}]_{lm}}}{4\pi(2l+1)} + \frac{F_l^2}{N_{b0}} \right]

   i.e. σ²/N for :math:`F_0` and σ²/(5N) for :math:`F_2` with N uniform directions, plus the noise of the normalisation by the mean of the :math:`N_{b0}` b = 0 volumes. The variance falls with l; the (2l+1) of Novikov et al. (2018) counts noise degrees of freedom, which set the bias of :math:`F_l`, not its variance. The default weights are 1/Var for ``'L2'`` (and mcmc) and 1/SD for ``'L1'`` / ``'huber'``, normalised to mean 1, so σ itself is not needed. In NODDI the weights change the estimates little: ODI is set almost entirely by :math:`F_2`, ficvf and fiso by :math:`F_0`.

.. note::
   Noise floor of the order-2 invariants. :math:`F_2` is a norm, so noise biases it upwards (:math:`E[\hat F_2^2] = F_2^2 + \sigma^2\,\mathrm{tr}[(Y^TY)^{-1}]_2/(20\pi)`, σ²/N for uniform directions); the tissue then looks more coherent and ODI is biased low (phantom: -0.06 at a b = 0 SNR of 20, -0.22 where ODI > 0.6). With ``extraData.noiseSigma`` the model of :math:`F_2` becomes :math:`\sqrt{F_2^2 + \text{floor}}`, which removed the bias on the phantom (+0.006 at SNR 20, +0.001 at 50; ODI RMSE 0.093 and 0.038 against 0.075 and 0.034 for 'full'). The floor needs the noise of the data as fitted: after denoising use an effective σ, e.g. the residual of a 'full' fit or the spread of repeated b = 0 volumes. A σ estimated before denoising overestimates it; in vivo this over-corrected (ODI pushed towards 1 where :math:`F_2` is small, in grey matter). ficvf and fiso from 'rotinv' are as precise as from 'full'.

.. note::
   Where the tissue fraction is small (fiso near 1: CSF, the brain edge) ficvf and ODI are not determined and take arbitrary values (with any fitting method); mask them, e.g. fiso < 0.7.

.. note::
   The data are normalised voxel-wise by the mean b = 0 signal for the fit; ``S0`` is returned in data units (the fitted relative ``S0`` times ``out.signalScale``). Background voxels (b = 0 signal below 1% of its 99th percentile) are removed from the mask; use ``out.mask`` in later analysis. As with the other model classes, ``fit`` adapts the object's parameter list to the solver and to ``fitting.signalType``, so construct a new object for each fit with a different solver or signal type.

``estimate()`` runs the automatic GPU memory manager, which fits large volumes in partitions (:ref:`automatic_memory_management`).

More options:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.regmap``
     - ``{'ficvf'}``
     - map regularised by askadam TV when ``fitting.lambda`` > 0

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply; the class defaults are listed in :ref:`askadam-class-defaults`.

Validation
^^^^^^^^^^
Against the UCL NODDI toolbox (v1.0, model ``WatsonSHStickTortIsoV_B0``, default fitting: grid search and maximum likelihood with a Rician noise model, σ estimated per voxel from the b = 0 volumes), on the protocol of an in vivo dataset (250 volumes: 26 b = 0, 32 directions at each of b = 0.4, 0.6, 0.9, 1.2, 1.6, 2.2, 3 ms/µm²):

* **Forward model**: largest difference in the normalised signal 1.3e-5 (median 2e-8) over 300 random parameter sets; the UCL toolbox truncates the expansion at l = 12.
* **Phantom** simulated with the UCL forward model (ficvf 0.1-0.9, ODI 0.03-0.83, fiso 0-0.3, random fibre directions; real-valued Gaussian noise), askadam L2:

.. list-table::
   :widths: 19 13 13 13 13 13 14
   :header-rows: 1

   * - Method
     - SNR
     - ficvf bias / RMSE
     - ODI bias / RMSE
     - fiso bias / RMSE
     - direction error (median)
     - time
   * - gpuNODDI 'full'
     - 20
     - +0.001 / 0.028
     - -0.003 / 0.075
     - 0.000 / 0.033
     - 4.9°
     - 16 s (4000 voxels, GPU)
   * - UCL toolbox
     - 20
     - +0.007 / 0.029
     - 0.000 / 0.070
     - +0.005 / 0.037
     - 5.0°
     - 123 s (1000 voxels, 12 CPU workers)
   * - gpuNODDI 'full'
     - 50
     - 0.000 / 0.011
     - -0.001 / 0.034
     - 0.000 / 0.014
     - 2.0°
     - 13 s (4000 voxels, GPU)
   * - UCL toolbox
     - 50
     - +0.001 / 0.012
     - -0.002 / 0.035
     - 0.000 / 0.014
     - 2.0°
     - 128 s (1000 voxels, 12 CPU workers)

* **In vivo** (2 axial slices of the same dataset, 8036 voxels, the preprocessed standard DWI): in voxels with fiso < 0.7, 'full' and the UCL toolbox agree voxel by voxel (correlation 0.993-0.994 for ficvf, 0.998-1.000 for ODI, 0.999-1.000 for fiso; white-matter medians 0.527 / 0.529 for ficvf and 0.224 / 0.224 for ODI). The differences larger than 0.05 (3% of the voxels) are in CSF-like voxels (fiso > 0.7), where neither fit determines ficvf or ODI. 'rotinv' agrees as well for ficvf and fiso; its grey-matter ODI median is 0.04 lower without the noise floor and 0.004 lower with it (σ from the residual of a 'full' fit).
* **Time**, whole brain (163780 voxels, 250 volumes, one NVIDIA L40S): 'full' 6.5 min, 'rotinv' 1.1 min (without the noise floor; about 3 times the iterations with it); the UCL toolbox would take about 4.4 h on 12 CPU workers at the measured 0.1 s per voxel per worker. GPU memory predicted by the memory manager: about 11.5 GB for 'full' and 1.7 GB for 'rotinv' (larger volumes are partitioned automatically).

In vivo example
^^^^^^^^^^^^^^^
A few slices of the public demo data fitted with the default settings (askadam; full signal and rotational invariants), with the UCL NODDI toolbox (CPU) for comparison, with MCMC (adaptive Metropolis-Hastings, 2 chains of 4×10\ :sup:`4` iterations) and with the option that matters most for this model. Script: ``tests/validation/model_figures/model_figure.m`` (``model_figure('NODDI', outDir)``).

.. image:: ../_images/models/NODDI_figure.png
   :width: 100%

.. include:: ../_generated/figure_notes/NODDI.rst

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuNODDI`` can be fitted with a hierarchical (population) prior and a spatial prior. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

Examples
^^^^^^^^
Example script for noise propagation (simulated data, 'full', 'rotinv' and mcmc):

.. literalinclude:: ../../NODDI/demo_noise_propagation.m
    :language: matlab

Example script for in vivo data (public demo data ds006181; 'full' and 'rotinv' with the noise floor):

.. literalinclude:: ../../NODDI/demo_gpuNODDI_invivo.m
    :language: matlab
