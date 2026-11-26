.. _supportedmodels-NEXI:

gpuNEXI
========

NEXI (Neurite EXchange Imaging) estimates neurite volume fraction, intra- and extra-neurite diffusivities, and the inter-compartment water exchange rate from multi-shell, multi-diffusion-time dMRI. It extends the Standard Model of white/gray matter diffusion with the anisotropic Kärger model of two exchanging compartments, and is fitted here using the spherical mean (rotationally invariant) signal to remove the confound of fibre orientation dispersion.

Reference: `Chan, K.-S., Ma, Y., Lee, H., Marques, J.P., Olesen, J.L., Coelho, S., Novikov, D.S., Jespersen, S.N., Huang, S.Y., Lee, H.-H., 2025. In vivo human neurite exchange time imaging at 500 mT/m diffusion gradients. Imaging Neuroscience 3, imag_a_00544. <https://doi.org/10.1162/imag_a_00544>`_

The model of two exchanging compartments (anisotropic Kärger model) for grey matter was proposed independently by:

* `Jelescu, I.O., de Skowronski, A., Geffroy, F., Palombo, M., Novikov, D.S., 2022. Neurite Exchange Imaging (NEXI): A minimal model of diffusion in gray matter with inter-compartment water exchange. NeuroImage 256, 119277. <https://doi.org/10.1016/j.neuroimage.2022.119277>`_
* `Olesen, J.L., Østergaard, L., Shemesh, N., Jespersen, S.N., 2022. Diffusion time dependence, power-law scaling, and exchange in gray matter. NeuroImage 251, 118976. <https://doi.org/10.1016/j.neuroimage.2022.118976>`_ (SMEX, the Standard Model with exchange)

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - spherical means at several diffusion times ``[x,y,z,Nvol]``
   * - Fitted parameters
     - neurite fraction ``fa``, ``Da``, ``De`` (µm²/ms), exchange rate ``ra`` (1/ms), ``p2`` (with ``lmax = 2``)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.001, ``decayRate`` 0.002, ``parameterTransform`` ``'sigmoid'``, loss ``'L1'``, start ``'likelihood'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``NEXI/demo_gpuNEXI_NoisePropagation.m``, ``NEXI/demo_gpuNEXI_NoisePropagation_advanced.m``, ``NEXI/demo_gpuNEXI_invivo.m``, ``NEXI/demo_gpuNEXI_invivo_bayes.m``

Usage
^^^^^
.. code-block::

    obj = gpuNEXI(bval, BDELTA, varargin)
    out = obj.estimate(dwi, mask, extradata, fitting);

Model parameters
^^^^^^^^^^^^^^^^
.. literalinclude:: ../../NEXI/gpuNEXI.m
    :language: matlab
    :lines: 28-32

Bounds, default start and MCMC step of each parameter (amplitude parameters relative to the data scale):

.. include:: ../_generated/params_gpuNEXI.rst

Options
^^^^^^^
``obj = gpuNEXI(bval, BDELTA);``

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - bval
     - 1xNshell b-values vector [ms/um2]
   * - BDELTA
     - 1xNshell diffusion time, same size as 'bval' [ms]
   * - varargin{1}
     - Number of gradient directions per shell, same size as 'bval' (Optional, default = 1 per shell)

``out = obj.estimate(dwi, mask, extradata, fitting);``

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - dwi
     - 4D dMRI data, can be either full acquisition or rotationally invariant signal [x,y,z,diffusion]
   * - mask
     - 3D mask, [x,y,z] (volumetric) | [1,Nvertex,Nhemi] (surface, see fitting.dataType below)
   * - extradata
     - Structure array with additional data (Optional unless noted)
   * - extradata.bval
     - 1D b-values [1xdiffusion], same order as 'dwi' [ms/um2] (Optional, only if 'dwi' is full acquisition)
   * - extradata.bvec
     - 2D b-vector [3xdiffusion], same order as 'dwi' (Optional, only if 'dwi' is full acquisition)
   * - extradata.ldelta
     - 1D gradient duration [1xdiffusion], same order as 'dwi' [ms] (Optional, only if 'dwi' is full acquisition)
   * - extradata.BDELTA
     - 1D diffusion time [1xdiffusion], same order as 'dwi' [ms] (Optional, only if 'dwi' is full acquisition)
   * - extradata.sigma
     - (``regularisationType = 'prior'``) prior width for each ``regmap`` parameter, struct with one field per parameter (see ``extradata.mu``)
   * - extradata.surf_dir
     - FreeSurfer surf directory (Required if fitting.dataType = 'surface')
   * - extradata.hemisphere
     - Cell array subset of {'lh','rh'} (Required if fitting.dataType = 'surface'; must match mask dim3)
   * - extradata.depth
     - Cortical depth, [0,1] (Optional, surface mode only, default = 0.5)
   * - fitting
     - Structure array for model parameter estimation (only class-specific options shown here)
   * - fitting.solver
     - Solver used for estimation, 'askadam' (default) | 'mcmc'. See note below.
   * - fitting.lmax
     - Maximum order of rotational invariant, 0 (default) | 2
   * - fitting.dataType
     - Data geometry, 'volumetric' (default) | 'surface'. See note below.
   * - fitting.regularisationType
     - Regularisation dispatch, 'TV' (default) | 'prior'. See note below.
   * - fitting.start
     - Starting point method, 'likelihood' (default) | 'default' | 1xM parameters array

.. note::
   ``fitting.dataType = 'surface'`` expects ``data``/``mask`` in ``[1, Nvertex, Nhemi]`` convention and requires ``extradata.surf_dir`` and ``extradata.hemisphere``. It bypasses ``fitting.TVmode`` entirely: spatial regularisation is dispatched through a mesh-based total variation operator over the cortical surface rather than the volumetric one. Automatic partitioning in surface mode is exact-only, so ``fitting.NSegmentUser`` must be ``1`` or the number of hemispheres.

   ``fitting.regularisationType = 'prior'`` fits a normal-distribution prior on the parameter(s) named in ``fitting.regmap`` instead of total variation, and requires ``extradata.mu`` and ``extradata.sigma`` (one field per name in ``fitting.regmap``). This path is available for either ``dataType``.

``estimate()`` runs the automatic GPU memory manager, which fits large volumes in partitions (:ref:`automatic_memory_management`).

More options:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.regmap``
     - ``'fa'``
     - map(s) regularised (TV, or the Gaussian prior with ``regularisationType = 'prior'``)
   * - ``extradata.mu``, ``extradata.sigma``
     - —
     - ``regularisationType = 'prior'``: prior mean and width for each ``regmap`` parameter
   * - ``extradata.noiseSigma``, ``extradata.priorLabels``
     - —
     - noise map and tissue labels for ``mcmc_bayes``

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply; the class defaults are listed in :ref:`askadam-class-defaults`.

In vivo example
^^^^^^^^^^^^^^^
A few slices of the public demo data fitted with the default settings, with MCMC (adaptive Metropolis-Hastings, 2 chains of 4×10\ :sup:`4` iterations) and with the option that matters most for this model. Script: ``tests/validation/model_figures/model_figure.m`` (``model_figure('NEXI', outDir)``).

.. image:: ../_images/models/NEXI_figure.png
   :width: 100%

.. include:: ../_generated/figure_notes/NEXI.rst

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuNEXI`` can be fitted with a hierarchical (population) prior and a spatial prior. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

Example script for in vivo data with the hierarchical prior (BSP) and the hierarchical + spatial prior:

.. literalinclude:: ../../NEXI/demo_gpuNEXI_invivo_bayes.m
    :language: matlab

Examples
^^^^^^^^
Example script for noise propagation:

.. literalinclude:: ../../NEXI/demo_gpuNEXI_NoisePropagation.m
    :language: matlab

Example script for noise propagation with full diffucion table:

.. literalinclude:: ../../NEXI/demo_gpuNEXI_NoisePropagation_advanced.m
    :language: matlab

Example script for in vivo data:

.. literalinclude:: ../../NEXI/demo_gpuNEXI_invivo.m
    :language: matlab
