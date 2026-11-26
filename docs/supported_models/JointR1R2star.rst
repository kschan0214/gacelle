.. _supportedmodels-JointR1R2star:

gpuJointR1R2starMapping
=========================

JointR1R2star jointly estimates R1 (=1/T1) and R2* from a single-compartment relaxometry model combining variable flip angle (VFA) spoiled gradient echo data with multi-echo GRE data. R1 is obtained from the DESPOT1 steady-state VFA signal model; R2* is obtained from the mono-exponential decay across echo times of the same acquisition, fitted jointly with R1 and the proton-density-weighted signal M0 in a single optimisation.

Signal model (spoiled gradient echo at flip angle :math:`\alpha` and echo time :math:`TE`):

.. math::

    S(\alpha, TE) = M_0 \, \sin\alpha \, \frac{1 - E_1}{1 - E_1 \cos\alpha} \, e^{-R_2^* TE},
    \qquad E_1 = e^{-R_1 \, TR}, \qquad \alpha = b_1 \, \alpha_{nominal}

with the transmit field :math:`b_1` from ``extraData.b1`` (or the actual flip angle from ``extraData.trueFlipAngle``).

Reference: `Deoni, S.C.L., Rutt, B.K., Peters, T.M., 2003. Rapid combined T1 and T2 mapping using gradient recalled acquisition in the steady state. Magnetic Resonance in Medicine 49, 515-526. <https://doi.org/10.1002/mrm.10407>`_ (VFA/DESPOT1 R1 model)

At a glance
^^^^^^^^^^^
.. list-table::
   :widths: 25 75

   * - Data
     - multi-echo GRE magnitude at several flip angles ``[x,y,z,Necho,Nfa]``
   * - Fitted parameters
     - ``M0`` (data units), ``R1`` (1/s), ``R2star`` (1/s)
   * - Solvers
     - askadam, mcmc (MH, ensemble), mcmc_bayes
   * - askadam defaults
     - ``initialLearnRate`` 0.01, ``decayRate`` 0.002, ``parameterTransform`` ``'linear'``, loss ``'L1'``, start ``'prior'`` (:ref:`askadam-class-defaults`)
   * - Demos
     - ``R1R2s/demo_gpuJointR1R2starMapping_NoisePropagation.m``, ``R1R2s/demo_gpuJointR1R2starMapping_invivo.m``, ``R1R2s/demo_gpuJointR1R2starMapping_invivo_bayes.m``

Usage
^^^^^
.. code-block::

    obj = gpuJointR1R2starMapping(te,tr,fa);
    [out] = obj.estimate( data, mask, extraData, fitting);

Model parameters
^^^^^^^^^^^^^^^^
.. literalinclude:: ../../R1R2s/gpuJointR1R2starMapping.m
    :language: matlab
    :lines: 25-29

Bounds, default start and MCMC step of each parameter (amplitude parameters relative to the data scale):

.. include:: ../_generated/params_gpuJointR1R2starMapping.rst

Options
^^^^^^^
``obj = gpuJointR1R2starMapping(te,tr,fa);``

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - te
     - 1xNte echo time [s]
   * - tr
     - repetition time [s]
   * - fa
     - 1xNfa flip angle vector [degree]

``[out] = obj.estimate( data, mask, extraData, fitting);``

.. list-table::
   :widths: 20 80
   :header-rows: 1

   * - Input
     - Description
   * - data
     - 5D MRI data, [x,y,z,t,fa]
   * - mask
     - 3D mask, [x,y,z]
   * - extraData
     - Structure array with additional data
   * - extraData.b1
     - 3D B1+ map [ratio], [x,y,z]
   * - fitting
     - Structure array for model parameter estimation (only class-specific options shown here)
   * - fitting.solver
     - Solver used for estimation, 'askadam' (default) | 'mcmc'. See note below.
   * - fitting.parameterTransform
     - askadam bound handling, 'linear' (default for this class) | 'sigmoid' | 'sine'; see the transform page
   * - fitting.start
     - Starting point method, 'prior' (default, closed-form) | 'default' | 1xM parameters array
   * - fitting.isWeighted
     - Weight the cost by echo intensity, true | false (default = false)
   * - fitting.weightMethod
     - Weighting method, '1stecho' (default) | 'norm'
   * - fitting.weightPower
     - Power order of the weight (default = 2)

``estimate()`` runs the automatic GPU memory manager, which fits large volumes in segments (:ref:`automatic_memory_management`).

More options:

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``extraData.trueFlipAngle``
     - —
     - actual flip angle map [deg] ``[x,y,z,Nfa]``; overrides ``b1`` × nominal flip angle
   * - ``extraData.noiseSigma``, ``extraData.priorLabels``
     - —
     - noise map and tissue labels for ``mcmc_bayes`` (:ref:`mcmc-bayes`)

All solver options (:ref:`askadam-overview`, :ref:`mcmc-overview`) apply; the class defaults are listed in :ref:`askadam-class-defaults`.

In vivo example
^^^^^^^^^^^^^^^
A few slices of the public demo data fitted with the default settings, with MCMC (adaptive Metropolis-Hastings, 2 chains of 4×10\ :sup:`4` iterations) and with the option that matters most for this model. Script: ``tests/validation/model_figures/model_figure.m`` (``model_figure('JointR1R2star', outDir)``).

.. image:: ../_images/models/JointR1R2star_figure.png
   :width: 100%

.. include:: ../_generated/figure_notes/JointR1R2star.rst

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuJointR1R2starMapping`` can be fitted with a hierarchical (population) prior and a spatial prior. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

Example script for in vivo data with the hierarchical prior (BSP) and the hierarchical + spatial prior:

.. literalinclude:: ../../R1R2s/demo_gpuJointR1R2starMapping_invivo_bayes.m
    :language: matlab

Examples
^^^^^^^^
Example script for noise propagation:

.. literalinclude:: ../../R1R2s/demo_gpuJointR1R2starMapping_NoisePropagation.m
    :language: matlab

Example script for in vivo data:

.. literalinclude:: ../../R1R2s/demo_gpuJointR1R2starMapping_invivo.m
    :language: matlab
