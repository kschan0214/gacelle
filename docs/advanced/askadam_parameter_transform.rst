.. _askadam-parameter-transform:

Parameter Space Transform
==========================

``askadam.m`` must optimise parameters that are physically constrained to a bounded interval ``[lb, ub]``. How those bounds are enforced during optimisation matters: a poor choice can cause parameters to become numerically stuck near the boundary, slowing or preventing convergence. This page explains the available strategies, controlled by ``fitting.parameterTransform`` (available from *GACELLE* v1.1; ``'sine'`` from v1.2).

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.parameterTransform``
     - ``'sigmoid'``
     - ``'sigmoid'``: unconstrained optimisation via logit/sigmoid reparameterisation (recommended). ``'linear'``: direct optimisation in the rescaled ``[0, 1]`` interval with hard clamping (v1.0 behaviour). ``'sine'`` (opt-in): unconstrained optimisation via a sine reparameterisation, see below.

Strengths and Weaknesses at a Glance
------------------------------------

.. list-table::
   :widths: 13 29 29 29
   :header-rows: 1

   * -
     - ``'sigmoid'`` (default)
     - ``'linear'``
     - ``'sine'`` (opt-in)
   * - Mapping
     - :math:`\theta = \text{lb} + \Delta\,\sigma(z)`, z unconstrained
     - :math:`\hat\theta \in [0,1]`, clamped after every step
     - :math:`\theta = \text{lb} + \Delta\,(\sin z + 1)/2`, z unconstrained
   * - Values the forward model sees
     - strictly inside ``(lb, ub)``
     - ``[lb, ub]``, the bounds included
     - ``[lb, ub]``, the bounds included
   * - Gradient near a bound
     - vanishes exponentially (:math:`\sigma(1-\sigma)`)
     - unchanged (full gradient)
     - vanishes linearly in the distance (:math:`\cos z`)
   * - Strengths
     - smooth, no clamping; safe when the forward model is singular at a bound (log(0), division by zero, :math:`\kappa \to \infty`); damps the drift of weakly determined parameters; the form used by the MCMC ``parameterTransform``; GACELLE's validated default
     - fastest convergence, also from a poor start; reaches a bound exactly when the data want it (volume fractions at 0 or 1); simplest
     - smooth, no clamping; approaches and reaches a bound much faster than ``'sigmoid'``; a step past a bound comes back (acts as a reflection)
   * - Weaknesses
     - slow when the solution, or the starting point, is at or near a bound: a start at a bound sits at :math:`|z| \approx 9` and needs thousands of steps to move; biases slowly converging parameters towards the start
     - not smooth at the bounds (the clamp is outside the gradient, so quasi-Newton and line-search methods are not suited); the forward model must be defined at the bounds; Adam's momentum can push against a bound (did not affect the benchmark below)
     - slower than ``'linear'`` near a bound; the forward model must be defined at the bounds; periodic, so z can drift between periods (harmless); new in v1.2, less tested
   * - Suggested for
     - models with singular edges or weakly determined parameters; MCMC-compatible setups; reproducing earlier GACELLE results
     - parameters whose values lie at or near a bound (volume fractions), forward model well defined there (``gpuNODDI`` default)
     - as ``'linear'`` when a smooth transform is preferred (e.g. with ``fitting.optimiser = 'lbfgs'``)

The Problem: Boundary Sticking in Linear Mode
----------------------------------------------

In ``'linear'`` mode, each parameter :math:`\theta` is linearly rescaled to the unit interval before optimisation:

.. math::

   \hat{\theta} = \frac{\theta - \text{lb}}{\text{ub} - \text{lb}} \in [0, 1]

Adam then optimises :math:`\hat{\theta}` directly, with hard clamping applied after each update to keep values inside ``[0, 1]``. This approach has a practical failure mode: Adam's second moment estimate :math:`v_t` accumulates the squared gradient over time. When a parameter approaches a boundary, gradients are repeatedly clipped to zero (by the clamp), causing :math:`v_t` to shrink toward zero. The effective Adam step size is proportional to :math:`1/\sqrt{v_t}`, which consequently diverges near the boundary — but because the clamp then immediately nullifies any update that would cross the bound, the parameter asymptotically crawls toward the boundary and effectively freezes there.

This is not a model identifiability problem. It is a numerical artifact of combining hard clamping with an adaptive step-size optimizer that accumulates second moment history. It can occur even when the true optimum is well inside the feasible region.

The Solution: Sigmoid Reparameterisation
-----------------------------------------

In ``'sigmoid'`` mode, the optimisation variable is transformed to an **unconstrained** space. Adam never sees the boundary at all.

**Initialisation (logit transform)**

Given a starting point :math:`\theta_0 \in [\text{lb}, \text{ub}]`, it is first normalised to ``(0, 1)`` and then mapped to the real line via the logit function:

.. math::

   \hat{\theta}_0 = \frac{\theta_0 - \text{lb}}{\text{ub} - \text{lb}}, \qquad
   z_0 = \log\!\left(\frac{\hat{\theta}_0}{1 - \hat{\theta}_0}\right)

Adam optimises :math:`z \in (-\infty, +\infty)` without any constraints or clamping.

**Recovery (sigmoid transform)**

At each iteration, physical parameter values are recovered from :math:`z` for use in the forward model and loss computation:

.. math::

   \theta = \text{lb} + (\text{ub} - \text{lb}) \cdot \sigma(z), \qquad \sigma(z) = \frac{1}{1 + e^{-z}}

Because :math:`\sigma(z) \in (0, 1)` for all finite :math:`z`, the recovered :math:`\theta` is always strictly inside ``(lb, ub)`` without any clamping. The transform is differentiable everywhere, so automatic differentiation operates normally through it.

**The eps_bound safeguard**

Before applying the logit transform at initialisation, starting points are clamped to ``[lb + eps, ub - eps]`` where ``eps = 1e-4 * (ub - lb)``. This is a purely numerical safeguard: logit diverges at exactly 0 and 1, and a user-provided starting point at or very near a boundary would produce ``Inf`` or ``NaN`` in :math:`z_0`. The clamp is intentionally narrow (0.01% of the parameter range) so that it does not meaningfully distort a well-chosen starting point.

.. note::
   ``eps_bound`` is not a soft constraint and does not define a forbidden zone during optimisation. Once :math:`z_0` is initialised, Adam optimises freely in unconstrained space and the sigmoid recovery can produce values arbitrarily close to ``lb`` or ``ub`` if the data support it.

Sine Reparameterisation (opt-in)
---------------------------------

With ``fitting.parameterTransform = 'sine'`` (as in MINUIT), Adam optimises an unconstrained :math:`z` and

.. math::

   \theta = \text{lb} + (\text{ub} - \text{lb}) \cdot \frac{\sin z + 1}{2}, \qquad z_0 = \arcsin(2\hat{\theta}_0 - 1)

As with the sigmoid there is no clamping and the transform is smooth, but its derivative :math:`(\text{ub}-\text{lb})\cos z / 2` vanishes only linearly in the distance to a bound (exponentially for the sigmoid), so parameters approach a bound in far fewer iterations. Unlike the sigmoid, :math:`\theta` reaches the bound exactly (at :math:`z = \pm\pi/2`), so the forward model must be defined at the bounds. The transform is periodic: a step past a bound comes back, which acts as a reflection. The starting point uses the same ``eps_bound`` clamp as the sigmoid.

Benchmark
---------

A standalone Adam loop (identical for every transform, learning rates matched so that one step moves the parameter by the same amount at mid-range) fitted NODDI (``gpuNODDI``, 250 volumes, 1000 voxels, b = 0 SNR 50), with 30% of voxels at ``fiso = 0`` exactly and 20% at ``ficvf >= 0.95``. From a good start all transforms reached the same solution by about 1000 iterations; they differed in speed and near the bounds:

.. list-table::
   :widths: 16 28 28 28
   :header-rows: 1

   * - Transform
     - ficvf / fiso RMSE after 300 iterations (good start)
     - after 3000 iterations (poor start)
     - fiso = 0 voxels reaching < 0.005 (poor start, 5000 iterations)
   * - ``'sigmoid'``
     - 0.024 / 0.022
     - 0.050 / 0.040
     - 0%
   * - ``'sine'``
     - 0.017 / 0.015
     - 0.035 / 0.023
     - 21%
   * - ``'linear'``
     - 0.013 / 0.012
     - 0.018 / 0.013
     - 67%

(converged: 0.012 / 0.012; the remaining voxels are held above 0.005 by the noise). On this problem the boundary sticking described above did not occur: ``'linear'`` was the fastest, and adding momentum handling at the bounds (projected Adam) or a reflection instead of the clamp gave identical results. ``'sigmoid'`` remains the safest choice when the forward model is singular at a bound or for weakly determined parameters (its flat tails damp their drift); ``'linear'`` or ``'sine'`` suit parameters whose values lie at or near a bound (volume fractions near 0 or 1). ``gpuNODDI`` uses ``'linear'`` by default.

Benchmark across the GACELLE models
------------------------------------

Scripts: ``tests/validation/askadam_benchmark/`` (``run_benchmark('transform', outDir)``, then ``analyse_transform_study(outDir)``). The numbers below were obtained with the generic learning rate (1e-3, no decay), before the per-model defaults of :ref:`askadam-learning-rate`.

Each model class was fitted with ``askadam`` to the phantom of its noise-propagation demo (``<Model>/demo_*noise*propagation*.m``: the demo's protocol, parameter ranges and SNR, 1000 voxels). The class defaults were used except for ``parameterTransform``, starting from the demo's starting point, at two iteration budgets: 300 iterations and the class default. The error measure is the median absolute error divided by the range of the true values, averaged over the parameters (``gpuDTI``: FA and MD; ``gpuDKI``: MK, AK, RK, FA and MD, with ``'L2'`` and ``constraint.lambda = 1``). The median is used because a few voxels with a near-zero apparent diffusivity give very large kurtosis errors.

.. list-table:: Median absolute error / range (lower is better), demo start
   :widths: 22 13 13 13 13 13 13
   :header-rows: 1

   * - Model
     - sigmoid (default budget)
     - linear (default budget)
     - sine (default budget)
     - sigmoid (300 iterations)
     - linear (300 iterations)
     - sine (300 iterations)
   * - R2star
     - 0.007
     - 0.007
     - 0.007
     - 0.187
     - **0.013**
     - 0.098
   * - JointR1R2star
     - 0.021
     - 0.021
     - 0.021
     - 0.199
     - **0.059**
     - 0.137
   * - GREMWI
     - **0.166**
     - 0.201
     - 0.181
     - 0.195
     - 0.188
     - 0.191
   * - MCRMWI
     - **0.342**
     - 0.469
     - 0.383
     - **0.293**
     - 0.371
     - 0.315
   * - IVIM
     - 0.153
     - 0.156
     - 0.149
     - 0.179
     - **0.156**
     - 0.168
   * - mcmicro
     - **0.152**
     - 0.175
     - 0.166
     - 0.172
     - 0.161
     - 0.162
   * - AxCaliberSMT
     - **0.128**
     - 0.139
     - 0.133
     - 0.121
     - 0.122
     - 0.116
   * - MEAxCaliberSMT
     - 0.184
     - 0.175
     - **0.168**
     - 0.149
     - 0.148
     - 0.145
   * - NEXI
     - **0.178**
     - 0.191
     - 0.185
     - 0.167
     - 0.166
     - 0.165
   * - SANDI
     - **0.328**
     - 0.355
     - 0.343
     - 0.362
     - 0.344
     - 0.348
   * - DTI
     - 0.078
     - 0.077
     - 0.078
     - 0.078
     - 0.077
     - 0.078
   * - DKI
     - 0.062
     - 0.062
     - 0.062
     - 0.069
     - 0.064
     - 0.067
   * - NODDI (full)
     - 0.058
     - 0.059
     - 0.058
     - 0.088
     - **0.058**
     - 0.068
   * - NODDI (rotinv)
     - 0.075
     - 0.077
     - 0.077
     - 0.102
     - **0.078**
     - 0.094

.. image:: ../getting_started/_images/askadam_transform_per_model.png
   :width: 100%

The figure also shows a second start (the class default starting point instead of the demo's), with the same conclusions. Two patterns hold across the models:

* **Short budgets: ``'linear'`` converges fastest.** At 300 iterations it was best or tied for every model except MCRMWI, by a large margin for the relaxometry models (R2*: 0.013 vs 0.187 with ``'sigmoid'``) and for NODDI. ``'sine'`` lies in between.
* **At convergence, the transforms tie for models with few, well-determined parameters** (R2*, JointR1R2*, DTI, DKI, NODDI). **For the multi-compartment models, ``'sigmoid'`` is best**: MCRMWI 0.34 vs 0.47 with ``'linear'``; GREMWI, mcmicro, SANDI, AxCaliberSMT and NEXI by 4-18%. This is not caused by the convergence criteria stopping each transform at a different point (several of them act on the optimisation variable, whose scale depends on the transform): with all stopping criteria off and the same number of iterations, the ranking was unchanged. The sigmoid's flat tails damp the drift of weakly determined parameters, which lowers their error. ``'sine'`` was best for IVIM and MEAxCaliberSMT, by 2-9%.

For MCRMWI, running to the full iteration count without the stopping criteria raised the error of every transform (0.54 vs 0.34 with ``'sigmoid'``). Its weakly determined parameters keep drifting, so the default stopping acts as a regulariser.

Properties and Trade-offs
--------------------------

**Slow convergence near boundaries is expected and acceptable**

The sigmoid reparameterisation does not eliminate slow behaviour near boundaries — it just means that slowness reflects genuine model physics rather than a numerical artifact. If the true optimum is near a boundary, the gradient of the loss with respect to :math:`z` passes through the sigmoid derivative :math:`\sigma(z)(1-\sigma(z))`, which is small when :math:`z` is large in magnitude. A parameter that genuinely belongs near a boundary will converge slowly because the *data* provide little gradient signal there, not because of the parameterisation.

**The loss surface geometry changes near bounds**

Compared to linear mode, the effective loss surface in :math:`z`-space is compressed near the boundaries and expanded near the centre of the feasible region. This can be beneficial (smoother gradients away from boundaries) but means that the scale of ``fitting.initialLearnRate`` has a slightly different interpretation. In practice, the default learn rate works well for most qMRI models.

**Bounds should reflect physical reality**

Because ``eps_bound`` is narrow and Adam optimises without constraints, ``fitting.lb`` and ``fitting.ub`` should be set to physically meaningful limits rather than conservative numerical guards. Overly tight bounds that exclude plausible physiological values will genuinely constrain the fit in sigmoid mode (since the true optimum could be mapped to a large :math:`|z|` where the gradient is weak).

**Per-parameter transforms are not supported**

``fitting.parameterTransform`` applies the same transform to all parameters. A per-parameter specification was considered and rejected as unnecessarily complex for the marginal benefit; the sigmoid transform is well-behaved for all bounded parameters.

Selecting a Mode
-----------------

.. list-table::
   :widths: 25 75
   :header-rows: 1

   * - Situation
     - Recommendation
   * - New fits, default usage
     - Use ``'sigmoid'`` (the default). It eliminates a real numerical artifact with negligible downside for most qMRI models.
   * - Reproducing v1.0 results exactly
     - Set ``fitting.parameterTransform = 'linear'``. Results will be numerically identical to GACELLE v1.0.
   * - Parameters with very wide bounds relative to the expected posterior
     - ``'sigmoid'`` is preferable — ``'linear'`` is most prone to boundary sticking when the ratio of prior range to posterior width is large.
   * - Values at or near a bound (e.g. volume fractions near 0 or 1), forward model defined at the bounds
     - ``'linear'`` (fastest in the benchmark above) or ``'sine'`` (smooth, no clamping).
   * - Multi-compartment models (MCRMWI, GREMWI, SANDI, NEXI, AxCaliberSMT, mcmicro)
     - ``'sigmoid'``: lowest error at convergence in the per-model benchmark.
   * - Class defaults
     - Chosen from the per-model benchmark at the default iteration budget; where the transforms tie (within 3%), ``'linear'``. ``'linear'``: ``gpuR2starMapping``, ``gpuJointR1R2starMapping``, ``gpuDTI``, ``gpuDKI``, ``gpuNODDI``, ``gpuMAPMRI`` (linear least-squares problem). ``'sine'``: ``gpuMEAxCaliberSMT``. ``'sigmoid'`` (askadam default): all other classes (full table: :ref:`askadam-class-defaults`) (for ``gpuIVIM``, ``'sine'`` was 2% better from the demo start but ``'sigmoid'`` 18% better from the default start).
   * - Few, well-determined parameters (R2*, JointR1R2*, DTI, DKI, NODDI) with a small iteration budget
     - ``'linear'``: same result at convergence, reached in far fewer iterations.
   * - Debugging a forward model that produces NaN/Inf
     - Temporarily switch to ``'linear'`` to simplify the computation graph during debugging; ``'sigmoid'`` adds a logit/sigmoid layer that can obscure the source of numerical issues.

Example
--------

No additional configuration is needed to use sigmoid mode — it is the default:

.. code-block:: matlab

   % Sigmoid mode (default): no extra fields required
   obj = askadam;
   out = obj.optimisation(data, mask, weights, parameters, fitting, FWDfunc, varargin);

To revert to linear mode:

.. code-block:: matlab

   fitting.parameterTransform = 'linear';

   obj = askadam;
   out = obj.optimisation(data, mask, weights, parameters, fitting, FWDfunc, varargin);

See also :ref:`askadam-convergence` and :ref:`automatic_memory_management`.