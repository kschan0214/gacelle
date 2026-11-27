.. _supportedmodels-overview:

Overview of the model classes
=============================

Every class has the same interface (``obj = gpu<Model>(acquisition...)``, ``out = obj.estimate(data, mask, extraData,
fitting)``; see :ref:`gettingstarted-quick-start`) and its own page with the full option list, defaults, method notes,
validation and examples.

.. list-table::
   :widths: 17 18 25 18 22
   :header-rows: 1

   * - Class (page)
     - Data
     - Fitted parameters
     - Solvers
     - Validation on the page
   * - :ref:`gpuR2starMapping <supportedmodels-r2starmapping>`
     - multi-echo GRE
     - M0, R2*
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuJointR1R2starMapping <supportedmodels-jointr1r2star>`
     - multi-echo GRE, several flip angles
     - M0, R1, R2*
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuGREMWI <supportedmodels-gremwi>`
     - multi-echo complex GRE
     - S0, MWF, IWF, R2* and frequency of each pool, background frequency, initial phase
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuMCRMWI <supportedmodels-mcrmwi>`
     - multi-echo complex GRE, several flip angles
     - as GREMWI plus R1 (IEW) and exchange rate kIEWM
     - askadam (optional priors), mcmc (MH), mcmc_bayes
     - in vivo effect of the priors
   * - :ref:`gpuDTI <supportedmodels-dti>`
     - diffusion, one diffusion time
     - S0, six tensor elements (optional free-water fraction)
     - askadam, mcmc, mcmc_bayes
     - free water vs DIPY
   * - :ref:`gpuDKI <supportedmodels-dki>`
     - multi-shell diffusion, b ≤ 3 ms/µm²
     - S0, six tensor elements, 15 kurtosis elements
     - askadam (constraint, spatial TV), mcmc, mcmc_bayes
     - constraint vs MRtrix; TV on phantom and in vivo
   * - :ref:`gpuIVIM <supportedmodels-ivim>`
     - low-b diffusion
     - S0, f, D, D*
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuMAPMRI <supportedmodels-mapmri>`
     - multi-shell diffusion, one diffusion time
     - Hermite coefficients (50 at order 6) → RTOP, RTAP, RTPP, MSD, QIV, NG
     - lsq, admm (positivity), askadam, mcmc
     - vs DIPY (with and without positivity)
   * - :ref:`gpuNODDI <supportedmodels-noddi>`
     - multi-shell diffusion
     - S0, ficvf, fiso, ODI, θ, φ (or rotational invariants)
     - askadam, mcmc, mcmc_bayes
     - vs the NODDI MATLAB toolbox
   * - :ref:`gpuSANDI <supportedmodels-sandi>`
     - multi-shell spherical means
     - Rs, fs, f, Da, De (clinical: Rs, fs, f)
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuSANDIX <supportedmodels-sandix>`
     - spherical means (and l = 2), several diffusion times
     - Rs, fs, fa, Da, De, ra (exchange rate), p2
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuESANDIX <supportedmodels-esandix>`
     - spherical means (and l = 2), several diffusion times
     - as SANDIX + fimp (impermeable neurites)
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuNEXI <supportedmodels-nexi>`
     - spherical means, several diffusion times
     - fa, Da, De, ra (exchange rate), p2
     - askadam (TV or prior), mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuAxCaliberSMT <supportedmodels-axcalibersmt>`
     - spherical means, very high b
     - axon radius a, f, fcsf, DeR
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuMEAxCaliberSMT <supportedmodels-meaxcalibersmt>` (experimental)
     - multi-echo spherical means
     - f, fcsf, DeR, r, R2e, k2a, R2c, S0
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpumcmicro <supportedmodels-mcmicro>`
     - spherical means (optionally several TE)
     - f, D, R2a, R2e
     - askadam, mcmc, mcmc_bayes
     - noise propagation
   * - :ref:`gpuPDF <supportedmodels-pdf>`
     - QSM: total field
     - background susceptibility chi_b
     - askadam
     -
   * - :ref:`gpumcTFI <supportedmodels-mctfi>`
     - QSM: multi-echo complex GRE
     - M0, R2*, susceptibility y, phase φ
     - askadam
     -

Groups
------

The model pages are grouped in the navigation by data type: relaxometry and myelin water (GRE), diffusion signal
representations (DTI, DKI, IVIM, MAP-MRI), diffusion microstructure (NODDI, SANDI, SANDIX, eSANDIX, NEXI, AxCaliberSMT,
MEAxCaliberSMT, mcmicro) and QSM.
