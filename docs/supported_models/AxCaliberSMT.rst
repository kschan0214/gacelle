.. _supportedmodels-AxCaliberSMT:

gpuAxCaliberSMT
===================

AxCaliberSMT estimates a per-voxel, orientation-invariant axon diameter index from multi-shell diffusion MRI. It generalises the original single-fibre AxCaliber model (restricted diffusion in cylindrical axons) under the spherical mean technique (SMT) framework, which removes the confounding effects of fibre orientation dispersion and crossing fibres by averaging the diffusion signal over all sampled directions within each shell prior to model fitting. The signal is modelled as a three-compartment mixture of intra-axonal (cylindrically restricted), extra-axonal (hindered, Gaussian), and CSF (free, isotropic) diffusion.

Reference: Fan, Q., Nummenmaa, A., Witzel, T., Ohringer, N., Tian, Q., Setsompop, K., Klawiter, E.C., Rosen, B.R., Wald, L.L., Huang, S.Y., 2020. Axon diameter index estimation independent of fiber orientation distribution using high-gradient diffusion MRI. NeuroImage 222, 117197.

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - spherical means at very high b, short δ ``[x,y,z,Nvol]``
   * - Fitted parameters
     - axon radius ``a`` (µm), intra-axonal fraction ``f``, CSF fraction ``fcsf``, extra-axonal radial diffusivity ``DeR`` (µm²/ms)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.003, ``decayRate`` 0.002, ``parameterTransform`` ``'sigmoid'``, loss ``'L1'``, start ``'likelihood'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``AxCaliberSMT/demo_gpuAxCaliberSMT_NoisePropagation.m``, ``AxCaliberSMT/demo_gpuAxCaliberSMT_invivoData.m``, ``AxCaliberSMT/demo_gpuAxCaliberSMT_invivo_bayes.m``, ``AxCaliberSMT/demo_gpuMEAxCaliberSMT_NoisePropagation.m``

Usage
^^^^^
.. code-block::

    obj = gpuAxCaliberSMT(b, delta, Delta, D0, Da, DeL, Dcsf, varargin)
    out = obj.estimate(s, mask, extraData, fitting);

Model parameters
^^^^^^^^^^^^^^^^
.. literalinclude:: ../../AxCaliberSMT/gpuAxCaliberSMT.m
    :language: matlab
    :lines: 25-29

Bounds, default start and MCMC step of each parameter (amplitude parameters relative to the data scale):

.. include:: ../_generated/params_gpuAxCaliberSMT.rst

Options
^^^^^^^
``obj = gpuAxCaliberSMT(b, delta, Delta, D0, Da, DeL, Dcsf);``

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - b
     - 1xNshell b-values vector [ms/um2]
   * - delta
     - 1xNshell diffusion gradient pulse width vector, aka little delta, same size as 'bval' [ms]
   * - Delta
     - 1xNshell diffusion time, aka big delta, same size as 'bval' [ms]
   * - D0
     - intra-cellular intrinsic diffusivity [um2/ms]
   * - Da
     - intra-cellular axial diffusivity [um2/ms]
   * - DeL
     - extra-cellular axial diffusivity [um2/ms]
   * - Dcsf
     - CSF diffusivity [um2/ms]

``out = obj.estimate(dwi, mask, extraData, fitting);``

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - dwi
     - 4D dMRI data, can be either full acquisition or SMT signal [x,y,z,diffusion]
   * - mask
     - 3D mask, [x,y,z]
   * - extradata
     - Structure array with additional data (Optional)
   * - extradata.bval
     - 1D b-values [1xdiffusion], same order as 'dwi' [ms/um2] (Optional, only if 'dwi' is full acquisition)
   * - extradata.bvec
     - 2D b-vector [3xdiffusion], same order as 'dwi' (Optional, only if 'dwi' is full acquisition)
   * - extradata.ldelta
     - 1D gradient duration [1xdiffusion], same order as 'dwi' [ms] (Optional, only if 'dwi' is full acquisition)
   * - extradata.BDELTA
     - 1D diffusion time [1xdiffusion], same order as 'dwi' [ms] (Optional, only if 'dwi' is full acquisition)
   * - fitting
     - Structure array for model parameter estimation (only class-specific options shown here)
   * - fitting.solver
     - Solver used for estimation, 'askadam' (default) | 'mcmc'. See note below.
   * - fitting.model
     - Intracellular restricted-diffusion signal representation, 'vangelderen' (default) | 'neuman'
   * - fitting.start
     - Starting point method, 'likelihood' (default) | 'default' | 1xM parameters array

``estimate()`` runs the automatic GPU memory manager, which fits large volumes in segments (:ref:`automatic_memory_management`).

More options:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.regmap``
     - ``'a'``
     - map(s) regularised by askadam TV when ``fitting.lambda`` > 0
   * - ``extradata.noiseSigma``, ``extradata.priorLabels``
     - —
     - noise map and tissue labels for ``mcmc_bayes``

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply; the class defaults are listed in :ref:`askadam-class-defaults`.

In vivo example
^^^^^^^^^^^^^^^
A few slices of the public demo data fitted with the default settings, with MCMC (adaptive Metropolis-Hastings, 2 chains of 4×10\ :sup:`4` iterations) and with the option that matters most for this model. Script: ``tests/validation/model_figures/model_figure.m`` (``model_figure('AxCaliberSMT', outDir)``).

.. image:: ../_images/models/AxCaliberSMT_figure.png
   :width: 100%

.. include:: ../_generated/figure_notes/AxCaliberSMT.rst

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuAxCaliberSMT`` can be fitted with a hierarchical (population) prior and a spatial prior. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

Example script for in vivo data with the hierarchical prior (BSP) and the hierarchical + spatial prior:

.. literalinclude:: ../../AxCaliberSMT/demo_gpuAxCaliberSMT_invivo_bayes.m
    :language: matlab

Examples
^^^^^^^^
Example script for noise propagation:

.. literalinclude:: ../../AxCaliberSMT/demo_gpuAxCaliberSMT_NoisePropagation.m
    :language: matlab

Example script for in vivo data:

.. literalinclude:: ../../AxCaliberSMT/demo_gpuAxCaliberSMT_invivoData.m
    :language: matlab
