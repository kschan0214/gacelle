.. _supportedmodels-sandix:

gpuSANDIX
=========

SANDIX (SANDI with exchange) adds a soma compartment to the neurite exchange model (NEXI / SMEX): neurites (sticks)
exchange water with the extracellular space, and soma (impermeable spheres) do not exchange. It is fitted to the
rotational invariants (spherical mean, and optionally l = 2) of multi-shell data acquired at two or more diffusion times:

.. math::

    \frac{S(b,\delta,\Delta)}{S_0} = f_s\, S_\text{soma}(b,\delta,\Delta;\,R_s, D_s)
      + (1-f_s)\, S_\text{Kärger}(b,\Delta;\,f_a, D_a, D_e, r_a),

where :math:`S_\text{soma}` is the signal of an impermeable sphere of radius :math:`R_s` in the Gaussian phase
approximation (finite pulse width :math:`\delta`, intrinsic diffusivity :math:`D_s`, default 2 µm²/ms) and
:math:`S_\text{Kärger}` the spherically averaged narrow-pulse Kärger signal of sticks (fraction :math:`f_a` of the
exchanging signal, diffusivity :math:`D_a`) exchanging with an isotropic compartment (:math:`D_e`) at the rate
:math:`r_a` (neurite to extracellular; detailed balance gives the reverse rate). The exchange time is
:math:`t_\text{ex} = (1-f_a)/r_a`.

Reference: `Olesen, J.L., Østergaard, L., Shemesh, N., Jespersen, S.N., 2022. Diffusion time dependence, power-law
scaling, and exchange in gray matter. NeuroImage 251, 118976. <https://doi.org/10.1016/j.neuroimage.2022.118976>`_
(SANDIX, Section 2.1.2). Related: SANDI (:ref:`supportedmodels-sandi`) and NEXI (:ref:`supportedmodels-nexi`); with
:math:`f_s = 0` the gpuSANDIX signal equals the gpuNEXI signal. See also :ref:`supportedmodels-esandix`.

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - multi-shell dMRI at two or more diffusion times ``[x,y,z,Nvol]`` (full data with b-table, or rotational invariants)
   * - Fitted parameters
     - soma radius ``Rs`` (µm), soma signal fraction ``fs``, neurite fraction of the exchanging signal ``fa``, ``Da``,
       ``De`` (µm²/ms), exchange rate ``ra`` (1/ms), ``p2`` (with ``lmax = 2``); derived exchange time ``tex`` (ms)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.001, ``decayRate`` 0.002, ``parameterTransform`` ``'sigmoid'``, loss ``'L1'``, start
       ``'likelihood'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``SANDIX/demo_gpuSANDIX_NoisePropagation.m``

Usage
^^^^^
.. code-block:: matlab

    obj = gpuSANDIX(bval, ldelta, BDELTA, Ds);          % b [ms/um2], pulse width and separation [ms], Ds [um2/ms]
    out = obj.estimate(dwi, mask, extradata, fitting);  % extradata.bval/.bvec/.BDELTA for full data

Model parameters
^^^^^^^^^^^^^^^^
Bounds, default start and MCMC step of each parameter:

.. include:: ../_generated/params_gpuSANDIX.rst

Options
^^^^^^^
.. list-table::
   :widths: 26 16 58
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``bval``, ``ldelta``, ``BDELTA`` (constructor)
     - —
     - b-value [ms/µm²], pulse width δ and separation Δ [ms] of each volume (or shell); δ and Δ may be scalars. One δ
       per (b, Δ) shell
   * - ``Ds`` (constructor)
     - 2
     - intrinsic soma diffusivity [µm²/ms] (Olesen et al. 2022)
   * - ``Nav`` (constructor)
     - ones
     - number of gradient directions per shell (weights)
   * - ``extradata.bval``, ``.bvec``, ``.BDELTA``
     - —
     - b-table of the full data; the class computes the rotational invariants
   * - ``fitting.lmax``
     - 0
     - rotational invariants used: 0 (spherical mean) or 2 (adds ``p2``)
   * - ``fitting.noiseModel``
     - ``'none'``
     - ``'ricianmean'``: fit the Rician mean of the spherical-mean signal (noise floor of magnitude data, ``lmax = 0``);
       needs ``extradata.noiseSigma``. As in :ref:`supportedmodels-nexi`
   * - ``extradata.noiseSigma``
     - —
     - noise SD of one magnitude DWI (data units; scalar or ``[x,y,z]``): for ``noiseModel = 'ricianmean'`` or the
       ``mcmc_bayes`` Rician likelihoods
   * - ``extradata.priorLabels``
     - —
     - tissue labels for ``mcmc_bayes``
   * - ``fitting.start``
     - ``'likelihood'``
     - starting points: ``'likelihood'`` (dictionary of simulated signals), ``'default'`` or a vector

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply.

Outputs
^^^^^^^
The model parameters and the exchange time ``tex`` = (1 − ``fa``) / ``ra`` [ms] (askadam: from each point estimate;
MCMC: from the posterior samples).

Approximations and limitations
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
* The exchange uses the narrow-pulse Kärger model, as gpuNEXI. Olesen et al. solved the Kärger rate equations for the
  actual gradient waveform; with long pulses (δ comparable to Δ) the narrow-pulse form is an approximation.
* The soma signal uses the Gaussian phase approximation with the finite pulse width (as gpuSANDI); soma do not
  exchange (Olesen et al.: SMEX and SANDIX are the limits of fully permeable and impermeable soma).
* The immobile-water offset of the paper (ex vivo) is not included.
* Like NEXI and SANDI, the model is weakly determined at clinical gradient strengths; check MCMC convergence
  (:ref:`mcmc-convergence`) and the posterior width.

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'`` the class can be fitted with a hierarchical
(population) and a spatial prior; the coupled priors need the whole volume in one GPU partition. See :ref:`mcmc-bayes`.

Examples
^^^^^^^^
Noise propagation (simulated data):

.. literalinclude:: ../../SANDIX/demo_gpuSANDIX_NoisePropagation.m
    :language: matlab
