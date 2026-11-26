.. _askadam-convergence:

askAdam.m Convergence Options
==============================

This page describes the convergence and stopping criteria available in ``askadam.m`` (v1.1). These options extend the basic ``fitting.convergenceValue`` / ``fitting.iteration`` controls with more robust alternatives designed for whole-volume qMRI fitting, where the aggregate loss can be dominated by a minority of poorly fitting voxels.

All options are set as fields of the ``fitting`` structure before calling ``obj.optimisation(...)``. All new fields default to sensible values — existing scripts require no changes.

Overview of Stopping Criteria
-------------------------------

``askadam.m`` stops when **any one** of the following conditions is met:

1. **Loss threshold**: the total loss drops below ``fitting.tol``.
2. **Loss convergence**: the convergence signal (either linear slope or EMA-based) is below ``fitting.convergenceValue`` for ``fitting.patienceConvergence`` consecutive checks.
3. **Step norm convergence**: the relative change in parameter values between iterations is below ``fitting.convergenceStepTol`` for ``fitting.patienceStep`` checks.
4. **Gradient norm convergence**: the gradient norm is below ``fitting.convergenceGradTol`` for ``fitting.patienceGrad`` checks.
5. **Maximum iterations**: ``fitting.iteration`` is reached.

Criteria 3 and 4 are independent of ``fitting.robustConvergence``. Criterion 2 is affected by both ``fitting.convergenceModel`` and ``fitting.robustConvergence``.

Convergence Model
------------------

``fitting.convergenceModel`` controls how the convergence signal for the loss is computed at each iteration.

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.convergenceModel``
     - ``'ema'``
     - ``'linear'``: slope of loss over the last ``convergenceWindow`` iterations. ``'ema'``: relative change in the exponential moving average (EMA) of the loss.
   * - ``fitting.convergenceWindow``
     - ``20``
     - Number of iterations over which the slope is computed. Used only when ``convergenceModel = 'linear'``.
   * - ``fitting.emaDecay``
     - ``0.95``
     - EMA decay factor. Higher values give a slower-responding, smoother signal. Used only when ``convergenceModel = 'ema'``.
   * - ``fitting.convergenceValue``
     - ``1e-6``
     - Threshold applied to the convergence signal (slope or EMA relative change). Optimisation stops when the signal is below this value for ``patienceConvergence`` consecutive checks.
   * - ``fitting.patienceConvergence``
     - ``5``
     - Number of consecutive checks below ``convergenceValue`` required before stopping.

**Formalism**

*Linear model.* The loss values from the last ``convergenceWindow`` iterations are held in a buffer :math:`\{L_1, L_2, \dots, L_N\}` (:math:`N =` ``convergenceWindow``). A first-order polynomial is fitted to this buffer by ordinary least squares:

.. math::

   L_i \approx m \cdot i + c, \qquad i = 1, \dots, N

Concretely, with design matrix :math:`A = [\,(1{:}N)^\top,\ \mathbf{1}\,]`, the slope and intercept are obtained from :math:`[m, c]^\top = A^{\dagger} \mathbf{L}` (least-squares solve). The convergence signal is the **negative slope**:

.. math::

   \text{convergence} = -m

so that a positive value corresponds to a decreasing loss (improvement), matching the sign convention described for ``fitting.convergenceValue`` (positive = decreasing loss). Optimisation is considered converged once this value drops below ``convergenceValue`` for ``patienceConvergence`` consecutive checks. Because :math:`m` has the same units as the loss itself, this signal is **not scale-invariant**: ``convergenceValue`` must be re-tuned if the loss magnitude changes substantially (e.g. switching loss functions, changing regularisation weight, or changing data scaling).

*EMA model.* Rather than fitting a window of past losses, an exponential moving average of the loss is updated incrementally at every iteration:

.. math::

   \text{EMA}_t = \delta \cdot \text{EMA}_{t-1} + (1 - \delta) \cdot L_t

where :math:`\delta` is ``fitting.emaDecay`` and :math:`L_t` is the current iteration's loss. The convergence signal is the **relative change** in the EMA between consecutive iterations:

.. math::

   \text{convergence} = \frac{\left| \text{EMA}_t - \text{EMA}_{t-1} \right|}{\left| \text{EMA}_{t-1} \right| + \varepsilon}

with :math:`\varepsilon = 10^{-8}` added to the denominator purely to avoid division by zero. Because this signal is a *relative* change, it is scale-invariant across loss functions, regularisation weights, and data magnitudes — a key practical advantage over the linear model. Note also that the EMA convergence signal is unsigned (it uses absolute value), so it cannot distinguish a decreasing loss from an increasing one; it only reports whether the loss has stabilised. ``fitting.convergenceValue`` should therefore be a small positive number regardless of sign convention used elsewhere.

.. note::
   The two models are not numerically comparable. A ``convergenceValue`` tuned for ``'linear'`` mode (an absolute slope, in loss units per iteration) will not have the same meaning under ``'ema'`` mode (a unitless relative change). If you switch ``convergenceModel``, re-tune ``convergenceValue`` rather than reusing the same number.

**When to use** ``'ema'``: The linear slope can oscillate around zero during the later stages of optimisation, causing premature or delayed stopping depending on the window position. The EMA signal smooths out these short-term fluctuations and responds to genuine sustained improvement rather than transient dips. ``'ema'`` is the default and is recommended for most use cases, especially with spatial regularisation where the loss surface is less smooth.

**When to use** ``'linear'``: If you need exact reproducibility with results obtained with earlier versions of GACELLE, set ``fitting.convergenceModel = 'linear'`` and ``fitting.convergenceWindow = 20``.

.. note::
   With ``convergenceModel = 'ema'``, the EMA already smooths transient dips before thresholding, so ``patienceConvergence = 1`` or ``2`` is often sufficient. The default of ``5`` adds a conservative extra layer that costs little in practice.

Step Norm and Gradient Norm Convergence
-----------------------------------------

These two signals are independent of ``fitting.robustConvergence`` and the convergence model. They provide complementary stopping criteria based on parameter movement and loss landscape flatness respectively.

.. list-table::
   :widths: 35 15 50
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.convergenceStepTol``
     - ``1e-6``
     - Relative parameter step norm threshold. Optimisation stops when the norm of the parameter update (relative to the parameter norm) is below this value. Set to ``0`` to disable.
   * - ``fitting.patienceStep``
     - ``5``
     - Patience for step norm criterion (consecutive checks below threshold required).
   * - ``fitting.convergenceGradTol``
     - ``1e-6``
     - Gradient norm threshold. Optimisation stops when the gradient norm is below this value. Set to ``0`` to disable.
   * - ``fitting.patienceGrad``
     - ``5``
     - Patience for gradient norm criterion (consecutive checks below threshold required).

With Adam, a small step norm does not necessarily imply a small gradient norm, because Adam normalises gradients via its second moment estimate. The step norm catches parameter stagnation; the gradient norm catches loss landscape flatness. Both are useful but can be disabled by setting their tolerance to ``0`` if you prefer to rely on the loss convergence signal alone.

.. _askadam-convergence-epsilon:

Adam Epsilon and Volume Size
-----------------------------

The ``askadam.m`` loss is a **mean** over all voxels and measurements. This keeps the loss value, the convergence thresholds and the regularisation weights independent of how many voxels are fitted. A side effect is that the gradient of each voxel's parameters carries a factor :math:`1/N_\text{vox}`:

.. math::

   L = \frac{1}{N_\text{vox} N_\text{meas}} \sum_{v} \sum_{m} w_{vm} \, \ell(r_{vm}), \qquad
   g_v = \frac{\partial L}{\partial \theta_v} \propto \frac{1}{N_\text{vox}}

Adam updates each parameter as

.. math::

   \theta_{t+1} = \theta_t - \alpha_t \, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}

where :math:`\hat m_t` and :math:`\hat v_t` are the bias-corrected running means of the gradient and the squared gradient, and :math:`\epsilon` is ``fitting.adamupdateEpsilon``. Two regimes follow:

- :math:`|g| \gg \epsilon`: the step is about :math:`\alpha`, whatever the size of the gradient. Every parameter moves at a similar rate, which is what makes Adam suited to parameters of very different sensitivity.
- :math:`|g| \ll \epsilon`: the step is about :math:`(\alpha/\epsilon)\, g`, i.e. plain gradient descent with a small learning rate. Weakly sensitive parameters then move very slowly, the loss stops improving, and the loss-based stopping rule ends the fit before they have converged. Their start values then act as a hidden prior.

Because :math:`g \propto 1/N_\text{vox}`, a larger volume pushes more parameters into the second regime. With the default ``fitting.adamupdateEpsilon = 1e-8``, a model with weakly determined parameters can therefore give different results for a slab and a whole brain, or for memory segments of different size.

.. list-table::
   :widths: 35 15 50
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.adamupdateEpsilonScaling``
     - ``'none'``
     - ``'none'``: Adam uses ``fitting.adamupdateEpsilon`` as given (behaviour of earlier versions). ``'voxel'``: Adam uses ``fitting.adamupdateEpsilon`` divided by the number of voxels in the current fit (per memory segment when the volume is segmented). Applies to ``fitting.optimiser = 'adam'`` only.

With ``'voxel'``, the update is the one Adam would take on the per-voxel loss (the sum over voxels of each voxel's mean loss). Scaling a gradient by :math:`c` scales :math:`\hat m_t` and :math:`\sqrt{\hat v_t}` by :math:`c`, so dividing :math:`\epsilon` by :math:`N_\text{vox}` is equivalent to multiplying the loss by :math:`N_\text{vox}`. In exact arithmetic the two are identical; in single precision they agree to rounding level. The loss, its reported value, the convergence criteria, ``fitting.convergenceGradTol`` and the balance between data fidelity and any regularisation term (``fitting.lambda`` or a custom regulariser) are unchanged, so no other setting needs re-tuning.

**When to use** ``'voxel'``: when results should not depend on the volume size or on memory segmentation, and when a model has weakly determined parameters that should reach convergence. In tests on multi-compartment GRE myelin water imaging (``gpuMCRMWI``), ``'voxel'`` gave the same MWF for a slab fitted alone, the same slab inside a 4x larger volume, and its two halves fitted separately (median voxelwise differences 0.01 pp, against 0.25 to 0.36 pp with ``'none'``), and reproduced a fully converged fit (epsilon 1e-12) to within 0.04 pp.

.. warning::
   ``'voxel'`` removes the implicit damping of weakly determined parameters by early stopping. Such parameters then move to wherever the data (and any model mismatch) pull them. If they should stay within a plausible range, add an explicit prior through a custom regularisation function, and inspect the parameter maps. ``'voxel'`` changes results compared with the default, so it is opt-in.

Example:

.. code-block:: matlab

   fitting.optimiser                = 'adam';
   fitting.adamupdateEpsilon        = 1e-8;      % per-voxel gradient scale
   fitting.adamupdateEpsilonScaling = 'voxel';   % effective epsilon = 1e-8 / Nvox

   out = askadam().optimisation(data, mask, weights, parameters, fitting, FWDfunc, varargin);

Quick Reference: Default Behaviour (v1.1)
------------------------------------------

With all defaults, ``askadam.m`` v1.1 will:

- Use **sigmoid parameter reparameterisation** (``parameterTransform = 'sigmoid'``), eliminating boundary-sticking at the cost of a modified loss surface near bounds.
- Use **EMA-based convergence** (``convergenceModel = 'ema'``, ``emaDecay = 0.95``) rather than the linear slope.
- **Robust convergence is disabled by default** (``robustConvergence = false``). Enable it explicitly (``= true``) if your data show persistent outlier voxels; see :ref:`askadam-robust-convergence` below.
- Stop on any of: loss threshold, EMA convergence, step norm, gradient norm, or maximum iterations.
- Use the Adam epsilon as given (``adamupdateEpsilonScaling = 'none'``); see `Adam Epsilon and Volume Size`_ for the volume-independent option.

To replicate v1.0 behaviour exactly (the model classes also set their own learning rate, transform and tolerances
from v1.2, see :ref:`askadam-class-defaults`)::

   fitting.initialLearnRate    = 1e-3;
   fitting.decayRate           = 0;
   fitting.parameterTransform  = 'linear';
   fitting.convergenceModel    = 'linear';
   fitting.robustConvergence   = false;
   fitting.convergenceStepTol  = 0;
   fitting.convergenceGradTol  = 0;

Example: Default Settings
--------------------------

No additional fields are required — the defaults are active automatically:

.. code-block:: matlab

   fitting.optimiser    = 'adam';
   fitting.iteration    = 1e4;
   fitting.lossFunction = 'L1';

   out = askadam().optimisation(data, mask, weights, parameters, fitting, FWDfunc, varargin);

Example: Disabling Robust Convergence
---------------------------------------

.. code-block:: matlab

   fitting.robustConvergence  = false;
   fitting.convergenceModel   = 'ema';    % EMA still active
   fitting.convergenceValue   = 1e-6;

   out = askadam().optimisation(data, mask, weights, parameters, fitting, FWDfunc, varargin);

Example: Replicating v1.0 Behaviour
--------------------------------------

.. code-block:: matlab

   fitting.parameterTransform  = 'linear';
   fitting.convergenceModel    = 'linear';
   fitting.convergenceWindow   = 20;
   fitting.convergenceValue    = 1e-8;    % restore your original value if different from 1e-6
   fitting.robustConvergence   = false;
   fitting.convergenceStepTol  = 0;
   fitting.convergenceGradTol  = 0;

   out = askadam().optimisation(data, mask, weights, parameters, fitting, FWDfunc, varargin);

.. _askadam-robust-convergence:

Robust Convergence and Outlier Handling (Experimental)
-------------------------------------------------------

When ``fitting.robustConvergence = true``, ``askadam.m`` identifies voxels whose loss is not improving relative to the main population and reduces their gradient contribution. The convergence signal (loss-based) is then computed on the main population only, preventing a small number of persistently difficult voxels from masking genuine convergence of the majority.

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.robustConvergence``
     - ``false``
     - Enable outlier-aware gradient downweighting and main-population convergence checking.
   * - ``fitting.outlierWeight``
     - ``0.1``
     - Gradient contribution of voxels classified as outliers, as a fraction of normal weight. ``0`` suppresses outlier gradients entirely; ``1`` disables downweighting.
   * - ``fitting.weightUpdateInterval``
     - ``5``
     - Number of iterations between outlier mask updates. Updating every iteration is noisier; larger values are more stable but slower to respond.
   * - ``fitting.outlierThresholdMethod``
     - ``'behaviour'``
     - Method for classifying outlier voxels. Currently ``'behaviour'`` (loss trajectory based); further options may be added in future releases.

**Outlier classification criteria**

A voxel is flagged as an outlier if it satisfies either of two criteria:

*Criterion A — stagnation relative to population (recent window)*

.. list-table::
   :widths: 35 15 50
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.outlierCheckWindow``
     - ``5``
     - Number of outlier mask update steps (each separated by ``weightUpdateInterval`` iterations) over which improvement is assessed for criterion A.
   * - ``fitting.outlierVoxelThres``
     - ``0.01``
     - A voxel must have improved its loss by less than this fraction (1%) over the check window to be flagged.
   * - ``fitting.outlierPopThres``
     - ``0.05``
     - The median population improvement over the same window must exceed this fraction (5%) for criterion A to activate. This prevents flagging voxels when the whole volume has stagnated.

*Criterion B — stagnation relative to initialisation (cumulative)*

.. list-table::
   :widths: 35 15 50
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.outlierInitThres``
     - ``0.05``
     - A voxel must have improved by less than this fraction (5%) from its initial loss to be flagged under criterion B.
   * - ``fitting.outlierInitPopThres``
     - ``0.20``
     - The median population improvement from initialisation must exceed this fraction (20%) for criterion B to activate.

*Reinstatement*

.. list-table::
   :widths: 35 15 50
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.outlierMinFlagDuration``
     - ``5``
     - Minimum number of update steps a voxel must remain flagged before it can be reinstated. Prevents rapid oscillation in the outlier mask.

.. note::
   The outlier mask has a one-iteration lag: it is computed from the loss at iteration *t* and applied from iteration *t+1*. This is an intentional design choice — computing the mask inside the autodiff graph would require ``extractdata`` calls that break gradient flow. TV regularisation gradients are unaffected by voxel downweighting.

.. warning::
   ``fitting.robustConvergence`` is disabled by default (``false``). Enable it (``= true``) for datasets where a minority of voxels are expected to stagnate persistently relative to the rest of the volume; it is not needed for typical well-conditioned data. Because GACELLE v1.0 did not include this mechanism, the default already reproduces v1.0 behaviour on this option.

See also :ref:`askadam-convergence` and `askAdam basic tutorial <https://gacelle.readthedocs.io/en/latest/getting_started/askadam_basic_tutorial.html>`_.