.. _askadam-learning-rate:

Learning Rate
=============

``askadam`` uses Adam with a decaying step size, :math:`\text{learningRate} = \text{initialLearnRate} / (1 + \text{decayRate} \cdot \text{epoch})`. From *GACELLE* v1.2 the 13 model classes of the study below set their own ``initialLearnRate`` and ``decayRate``; ``gpuMAPMRI`` (whitened, converges in tens of iterations), ``gpuPDF`` and ``gpumcTFI`` use the generic ``askadam`` default ``1e-3`` / ``0``. The values come from the per-model study below. Setting either field in ``fitting`` overrides the class default.

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Field
     - Default
     - Description
   * - ``fitting.initialLearnRate``
     - per class (table below)
     - initial Adam step size, in the units of the optimisation variable (after ``parameterTransform``)
   * - ``fitting.decayRate``
     - per class (table below)
     - step-size decay per iteration; ``0`` keeps the step size constant

To reproduce results from before v1.2 set ``fitting.initialLearnRate = 1e-3`` and ``fitting.decayRate = 0``.

Study design
------------

Scripts: ``tests/validation/askadam_benchmark/`` (``run_benchmark('learningrate', outDir)``, then ``analyse_learning_rate_study(outDir)``; see its README).

Each model class was fitted with ``askadam`` to the phantom of its noise-propagation demo (as in :ref:`askadam-parameter-transform`: the demo's protocol, parameter ranges and SNR, 1000 voxels), with its default ``parameterTransform`` and all other class defaults. Grid: ``initialLearnRate`` 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1 × ``decayRate`` 0, 5e-4, 2e-3 × two starts (the demo's starting point and the class default) × iteration budgets 100, 300 and the class default: 1512 fits.

* **Error:** median absolute error divided by the range of the true values, averaged over the parameters (``gpuDTI``: FA, MD; ``gpuDKI``: MK, AK, RK, FA, MD).
* **Robustness:** the worse of the two starts, at the class default iteration budget, relative to the best setting of that model (1.00 = best; 1.03 = 3% worse).
* **Speed:** the number of iterations used (the stopping criteria are the class defaults); times are indicative (shared GPU).
* **Choice per model:** among the settings within 3% of the model's best, the one with the fewest iterations; when several reach the iteration limit, the one with the lowest error.

Defaults per model
------------------

.. list-table:: Relative error (worse start) / iterations / time, default budget
   :widths: 20 20 30 30
   :header-rows: 1

   * - Model
     - ``initialLearnRate`` / ``decayRate`` (new default)
     - new default
     - previous default (``1e-3`` / ``0``)
   * - R2star
     - ``0.03`` / ``5e-4``
     - 1.000 / 10,000 / 44.0 s
     - 1.076 / 10,000 / 31.2 s
   * - JointR1R2star
     - ``0.01`` / ``2e-3``
     - 1.007 / 331 / 2.6 s
     - 1.022 / 1,704 / 8.6 s
   * - GREMWI
     - ``1e-3`` / ``0``
     - 1.000 / 10,000 / 96.1 s
     - 1.000 / 10,000 / 96.1 s
   * - MCRMWI
     - ``3e-3`` / ``5e-4``
     - 1.003 / 1,893 / 51.2 s
     - 1.000 / 2,961 / 79.0 s
   * - IVIM
     - ``3e-3`` / ``2e-3``
     - 1.000 / 2,000 / 8.4 s
     - 1.016 / 2,000 / 8.3 s
   * - mcmicro
     - ``3e-3`` / ``2e-3``
     - 1.000 / 10,000 / 37.2 s
     - 1.066 / 10,000 / 37.1 s
   * - AxCaliberSMT
     - ``3e-3`` / ``2e-3``
     - 1.007 / 5,057 / 31.5 s
     - 1.057 / 6,781 / 32.1 s
   * - MEAxCaliberSMT
     - ``0.01`` / ``5e-4``
     - 1.026 / 982 / 10.2 s
     - 1.012 / 4,101 / 23.6 s
   * - NEXI
     - ``1e-3`` / ``2e-3``
     - 1.000 / 10,000 / 101.4 s
     - 1.099 / 8,006 / 80.7 s
   * - SANDI
     - ``0.03`` / ``2e-3``
     - 1.010 / 4,158 / 21.1 s
     - 1.004 / 10,000 / 47.1 s
   * - DTI
     - ``3e-3`` / ``0``
     - 1.020 / 194 / 1.7 s
     - 1.007 / 386 / 2.5 s
   * - DKI
     - ``0.01`` / ``2e-3``
     - 1.015 / 937 / 13.5 s
     - 1.019 / 2,286 / 29.3 s
   * - NODDI (full)
     - ``0.03`` / ``0``
     - 1.000 / 221 / 4.3 s
     - 1.008 / 557 / 11.0 s
   * - NODDI (rotinv)
     - ``0.01`` / ``0``
     - 1.001 / 259 / 2.3 s
     - 1.001 / 958 / 5.2 s

.. image:: ../getting_started/_images/askadam_learning_rate_per_model.png
   :width: 100%

The figure shows the relative error of every setting (columns: ``initialLearnRate`` / ``decayRate``) for every model (rows); white is the model's best.

* **Speed:** the new defaults are 1.5-3.3 times faster for JointR1R2*, MCRMWI, MEAxCaliberSMT, SANDI, DTI, DKI and NODDI, at the same accuracy (within 3%).
* **Accuracy:** for the models where ``1e-3`` / ``0`` was furthest from the best, the new defaults lower the error: NEXI 9%, R2* 7%, mcmicro 6%, AxCaliberSMT 5%. NEXI uses about 20% more iterations for this.
* **No single setting suits every model.** Simple models with ``'linear'`` transform (R2*, JointR1R2*, DTI, DKI, NODDI) tolerate large steps (1e-2 to 3e-2); the multi-compartment models with ``'sigmoid'`` need smaller ones (1e-3 to 3e-3), and GREMWI keeps ``1e-3`` / ``0``.
* **Iteration limit:** GREMWI, SANDI (before), mcmicro, R2* and NEXI often run to the default limit (10\ :sup:`4` iterations), whatever the learning rate: for them the stopping criteria, not the step size, limit the speed (see :ref:`askadam-convergence-epsilon`).
* **IVIM, D\* on large volumes:** on whole-brain volumes of the OSIPI brain phantom (:ref:`supportedmodels-ivim`), ``3e-3`` / ``2e-3`` leaves D* well below its minimum after 10\ :sup:`4` iterations (median −46% at SNR 200); ``1e-2`` / ``0`` reaches −3% there, but makes f and D noisier below SNR 100 (more high-f, low-D voxels). The default is kept; raise the learning rate when D* matters and the SNR is high.

Across the models
-----------------

.. list-table:: One setting for all models: number of models within 3% of their best (of 14), worst relative error, median iterations relative to ``1e-3`` / ``0``
   :widths: 30 20 25 25
   :header-rows: 1

   * - ``initialLearnRate`` / ``decayRate``
     - models within 3%
     - worst relative error
     - iterations (relative)
   * - ``3e-4`` / ``0``
     - 9
     - 1.231
     - 1.24
   * - ``1e-3`` / ``0``
     - 10
     - 1.099
     - 1.00
   * - ``1e-3`` / ``5e-4``
     - 9
     - 1.098
     - 1.00
   * - ``1e-3`` / ``2e-3``
     - 6
     - 1.333
     - 1.11
   * - ``3e-3`` / ``0``
     - 7
     - 1.196
     - 0.78
   * - ``3e-3`` / ``5e-4``
     - 9
     - 1.099
     - 0.87
   * - ``3e-3`` / ``2e-3``
     - 11
     - 1.093
     - 0.87
   * - ``1e-2`` / ``0``
     - 5
     - 1.256
     - 0.90
   * - ``1e-2`` / ``2e-3``
     - 7
     - 1.117
     - 0.70
   * - ``3e-2`` / ``2e-3``
     - 7
     - 1.203
     - 0.52
   * - ``0.1`` / ``0``
     - 1
     - 3.480
     - 1.00
   * - ``0.1`` / ``2e-3``
     - 3
     - 1.416
     - 0.95

``1e-3`` / ``0`` (the generic default) and ``3e-3`` / ``2e-3`` are the most robust single settings; ``0.1`` is too large for every model. A decay helps only with steps of 3e-3 and larger.

These results are for phantoms with the demos' protocols and SNR. For data that differ much (e.g. much lower SNR or fewer measurements), or for a new model class, a short scan of ``initialLearnRate`` (1e-3, 3e-3, 1e-2) on a few slices is worthwhile.
