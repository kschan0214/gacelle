.. _askadam-overview:

askadam: optimisation on the GPU
================================

``askadam`` estimates the parameters of all voxels in one optimisation problem,

.. math::

    \hat\theta = \arg\min_\theta \; \frac{1}{N}\sum_{v \in M} \ell\big(w_v (S_v - f(\theta_v))\big) \; + \; R(\theta),

where :math:`M` is the mask (:math:`N` voxels), :math:`w` the weights, :math:`S` the data, :math:`f` the forward model,
:math:`\ell` the loss (L1, L2, Huber or MSE) and :math:`R` an optional regulariser (spatial total variation or a
model-specific penalty). The gradient of the whole loss is computed by automatic differentiation
(``dlgradient``), so a forward model is all a new model needs; all voxels are updated at once on the GPU with Adam.
Without a regulariser the problem separates into independent voxel-wise fits that share the optimiser state; with L2
and one voxel it is ordinary non-linear least squares.

How a fit runs
--------------

Inside a model class's ``estimate``:

1. the data are rescaled (:ref:`gettingstarted-data-conventions`) and the volume is split into GPU partitions if needed
   (:ref:`automatic_memory_management`);
2. a starting point is computed (``fitting.start``): ``'prior'`` (a closed-form or grid estimate, e.g. a log-linear
   tensor fit or a dictionary search), ``'likelihood'`` (the best match in a simulated dictionary),
   ``'default'`` (the class's fixed start), or a user map ``pars0``;
3. Adam iterates until a stopping criterion fires (:ref:`askadam-convergence`) or ``fitting.iteration`` is reached;
4. the outputs are ``out.final`` (the last iterate) and ``out.min`` (the iterate with the lowest loss), with the loss
   maps (``out.final.resloss``) and class-specific derived maps (``out.final.derived``).

Loss functions
--------------

.. list-table::
   :widths: 15 85
   :header-rows: 1

   * - ``lossFunction``
     - Use
   * - ``'L1'`` (default)
     - Mean absolute residual. Robust to outlier measurements (motion, artefacts); slightly less efficient than L2 for
       Gaussian noise.
   * - ``'L2'``
     - Least squares: the maximum-likelihood fit for Gaussian noise. Use it to compare with least-squares tools. Set
       ``tol = 0`` at high SNR (the absolute loss threshold can stop the fit at the start).
   * - ``'huber'``
     - Quadratic for small, linear for large residuals: between L1 and L2.
   * - ``'MSE'``
     - Mean squared error without weights.

Main options
------------

The full list with defaults is in the API reference (:ref:`api-askadam-optimisation`). The options most users touch:

.. list-table::
   :widths: 28 17 55
   :header-rows: 1

   * - Option
     - Generic default
     - Description
   * - ``lossFunction``
     - ``'L1'``
     - see above
   * - ``iteration``
     - 1e4
     - maximum number of iterations
   * - ``initialLearnRate``, ``decayRate``
     - 1e-3, 0
     - Adam step size and its decay; set per class (:ref:`askadam-learning-rate`)
   * - ``parameterTransform``
     - ``'sigmoid'``
     - how the bounds are enforced: ``'sigmoid'``, ``'linear'``, ``'sine'``; set per class
       (:ref:`askadam-parameter-transform`)
   * - ``tol``, ``convergenceValue``, ``convergenceStepTol``, ``convergenceGradTol``, ``patience``
     - 1e-3, 1e-6, 1e-6, 1e-6, 5
     - stopping criteria (:ref:`askadam-convergence`)
   * - ``lambda``, ``regmap``, ``TVmode``, ``voxelSize``
     - 0, —, ``'2D'``, [2 2 2]
     - spatial total-variation regularisation (:ref:`askadam-regularisation`)
   * - ``adamupdateEpsilonScaling``
     - ``'none'``
     - ``'voxel'``: results independent of the number of voxels (:ref:`askadam-convergence-epsilon`)
   * - ``optimiser``
     - ``'adam'``
     - ``'sgdm'``, ``'rmsprop'``, ``'lbfgs'`` (:ref:`api-askadam-lbfgs`)
   * - ``autoMemManage``, ``NSegmentUser``
     - true, —
     - GPU memory partitioning (:ref:`automatic_memory_management`)

.. _askadam-class-defaults:

Defaults of the model classes
-----------------------------

Each class layers its own defaults on the generic ones, chosen from per-model benchmarks
(:ref:`askadam-learning-rate`, :ref:`askadam-parameter-transform`). Any field set in ``fitting`` overrides them.
``regmap`` is the map regularised when ``lambda > 0``; "—" means the generic default applies.

.. include:: ../_generated/askadam_class_defaults.rst
