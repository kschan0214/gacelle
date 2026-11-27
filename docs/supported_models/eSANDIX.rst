.. _supportedmodels-esandix:

gpuESANDIX
==========

eSANDIX extends SANDIX (:ref:`supportedmodels-sandix`) with a population of impermeable neurites (for example
myelinated axons), which have the same diffusivity as the exchanging neurites but do not exchange water. Olesen et al.
introduced it because the impermeable sticks let the model reproduce the stick power-law of the grey-matter signal at
high b. It is fitted to the rotational invariants of multi-shell data at two or more diffusion times:

.. math::

    \frac{S(b,\delta,\Delta)}{S_0} = f_s\, S_\text{soma}(b,\delta,\Delta;\,R_s, D_s)
      + (1-f_s)\left[ f_\text{imp}\, S_\text{stick}(b;\,D_a)
      + (1-f_\text{imp})\, S_\text{Kärger}(b,\Delta;\,f_a, D_a, D_e, r_a) \right],

with :math:`S_\text{stick}` the spherically averaged signal of impermeable sticks and the other terms as in SANDIX.
:math:`f_\text{imp}` is the impermeable-stick fraction of the non-soma signal (fraction of the total signal:
:math:`(1-f_s)f_\text{imp}`).

Reference: `Olesen, J.L., Østergaard, L., Shemesh, N., Jespersen, S.N., 2022. Diffusion time dependence, power-law
scaling, and exchange in gray matter. NeuroImage 251, 118976. <https://doi.org/10.1016/j.neuroimage.2022.118976>`_
(eSANDIX, Section 2.1.2). With :math:`f_\text{imp} = 0` the gpuESANDIX signal equals the gpuSANDIX signal.

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - multi-shell dMRI at two or more diffusion times ``[x,y,z,Nvol]`` (full data with b-table, or rotational invariants)
   * - Fitted parameters
     - soma radius ``Rs`` (µm), soma signal fraction ``fs``, impermeable-stick fraction ``fimp`` (of the non-soma signal),
       neurite fraction of the exchanging signal ``fa``, ``Da``,
       ``De`` (µm²/ms), exchange rate ``ra`` (1/ms), ``p2`` (with ``lmax = 2``); derived exchange time ``tex`` (ms)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.001, ``decayRate`` 0.002, ``parameterTransform`` ``'sigmoid'``, loss ``'L1'``, start
       ``'likelihood'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``SANDIX/demo_gpuESANDIX_NoisePropagation.m``

Usage
^^^^^
.. code-block:: matlab

    obj = gpuESANDIX(bval, ldelta, BDELTA, Ds);          % b [ms/um2], pulse width and separation [ms], Ds [um2/ms]
    out = obj.estimate(dwi, mask, extradata, fitting);  % extradata.bval/.bvec/.BDELTA for full data

Model parameters
^^^^^^^^^^^^^^^^
Bounds, default start and MCMC step of each parameter:

.. include:: ../_generated/params_gpuESANDIX.rst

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
* The impermeable and exchanging sticks share ``Da`` and ``p2`` (as in the paper).
* Like NEXI and SANDI, the model is weakly determined at clinical gradient strengths; check MCMC convergence
  (:ref:`mcmc-convergence`) and the posterior width.
* **MCMC mixes poorly for eSANDIX.** In a simulated phantom (two diffusion times, b up to 17.8 ms/µm²), adaptive
  Metropolis-Hastings with 4 chains of 10\ :sup:`5` iterations left R-hat above 1.1 in more than half of the voxels
  for ``fimp``, ``fa``, ``Da``, ``De`` and ``ra``. Chains started at the true values also drifted, towards fast exchange
  and a larger ``fimp`` (median ``tex`` −90%, ``fimp`` +0.17). Use askadam (multiple starts, ``fitting.start =
  'likelihood'``) for eSANDIX, and use MCMC only with a convergence check.

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'`` the class can be fitted with a hierarchical
(population) and a spatial prior; the coupled priors need the whole volume in one GPU partition. See :ref:`mcmc-bayes`.

Examples
^^^^^^^^
Noise propagation (simulated data):

.. literalinclude:: ../../SANDIX/demo_gpuESANDIX_NoisePropagation.m
    :language: matlab
