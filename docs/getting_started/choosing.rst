.. _gettingstarted-choosing:

Choosing a model and a solver
=============================

Which model
-----------

.. list-table::
   :widths: 32 30 38
   :header-rows: 1

   * - Your data
     - Model class
     - Main outputs
   * - Multi-echo GRE magnitude (or real)
     - :ref:`gpuR2starMapping <supportedmodels-r2starmapping>`
     - M0, R2*
   * - Multi-echo GRE at several flip angles
     - :ref:`gpuJointR1R2starMapping <supportedmodels-jointr1r2star>`
     - M0, R1, R2*
   * - Multi-echo complex GRE (one flip angle)
     - :ref:`gpuGREMWI <supportedmodels-gremwi>`
     - myelin water fraction (3-pool model)
   * - Multi-echo complex GRE, several flip angles
     - :ref:`gpuMCRMWI <supportedmodels-mcrmwi>`
     - MWF with T1 and exchange
   * - Diffusion, b ≤ 1 ms/µm²
     - :ref:`gpuDTI <supportedmodels-dti>` (optional free-water elimination)
     - FA, MD, AD, RD, eigenvectors
   * - Diffusion, b ≤ 2.5–3 ms/µm²
     - :ref:`gpuDKI <supportedmodels-dki>`
     - DTI metrics plus MK, AK, RK
   * - Diffusion, low b-values (≤ 0.9 ms/µm²)
     - :ref:`gpuIVIM <supportedmodels-ivim>`
     - perfusion fraction f, D, D*
   * - Multi-shell diffusion, one diffusion time
     - :ref:`gpuMAPMRI <supportedmodels-mapmri>`, :ref:`gpuNODDI <supportedmodels-noddi>`
     - propagator indices (RTOP, RTAP, MSD, NG); neurite density and orientation dispersion
   * - Multi-shell, high b (≥ 3 ms/µm²), spherical means
     - :ref:`gpuSANDI <supportedmodels-sandi>`, :ref:`gpumcmicro <supportedmodels-mcmicro>`
     - soma and neurite fractions, soma radius; intra-axonal fraction and diffusivity
   * - Several diffusion times
     - :ref:`gpuNEXI <supportedmodels-nexi>`
     - exchange time, neurite fraction and diffusivities
   * - Very high b, short δ (axon diameter protocols)
     - :ref:`gpuAxCaliberSMT <supportedmodels-axcalibersmt>`, ``gpuMEAxCaliberSMT`` (experimental, multi-echo)
     - axon radius
   * - QSM: total field and mask
     - :ref:`gpuPDF <supportedmodels-pdf>`, :ref:`gpumcTFI <supportedmodels-mctfi>`
     - background field removal; susceptibility map

See :ref:`supportedmodels-overview` for parameters, supported solvers and validation of every class.

Which solver
------------

.. list-table::
   :widths: 18 34 24 24
   :header-rows: 1

   * - ``fitting.solver``
     - What it does
     - Use it for
     - Cost
   * - ``'askadam'`` (default)
     - Gradient-based optimisation of all voxels at once on the GPU (Adam). Point estimate. Supports spatial
       regularisation and user-defined penalties.
     - Maps for a study; spatially regularised fits.
     - Seconds to minutes per volume.
   * - ``'mcmc'``
     - Metropolis-Hastings (``algorithm = 'MH'``) or affine-invariant ensemble (``'ensemble'``) sampling of each
       voxel's posterior. Mean, median, SD, IQR of the posterior.
     - Uncertainty; weakly determined parameters; checking askadam.
     - 10–100× askadam.
   * - ``'mcmc'`` with ``mcmcClass = 'mcmc_bayes'`` (experimental)
     - MCMC with population (hierarchical) and spatial (MRF) priors, Rician and marginal likelihoods.
     - Low SNR, weakly determined parameters, group priors per tissue label.
     - Like MCMC, whole volume in one GPU partition.
   * - ``'lsq'``, ``'admm'`` (MAP-MRI only)
     - Closed-form regularised least squares; exact positivity constraint.
     - MAP-MRI.
     - Seconds.

askadam settings that matter
----------------------------

* **Loss** (``fitting.lossFunction``): ``'L1'`` (askadam's default; robust to outliers), ``'L2'`` (least squares,
  matches Gaussian noise; default for MAP-MRI). Use ``'L2'`` when comparing with a least-squares tool.
* **Learning rate and parameter transform** are set per model class from benchmarks
  (:ref:`askadam-learning-rate`, :ref:`askadam-parameter-transform`); you rarely need to change them.
* **Stopping**: see :ref:`askadam-convergence`. With ``'L2'``, the absolute loss tolerance ``tol`` can stop a fit at
  the start when the SNR is high; the diffusion tensor and NODDI classes set ``tol = 0``.

MCMC settings that matter
-------------------------

For a reliable posterior with Metropolis-Hastings:

.. code-block:: matlab

    fitting = struct('solver', 'mcmc', 'algorithm', 'MH', 'iteration', 2e4, 'burnin', 1e4, ...
                     'repetition', 4, 'overdisp', 0.01, 'parameterTransform', 'sigmoid', ...
                     'adaptStepSize', true, 'adaptCovariance', true);

Check ``out.diagnostics.rhat`` (aim for ≤ 1.01 for every parameter) — see :ref:`mcmc-sampler-options`.
