.. _gettingstarted-quick-start:

Quick start
===========

This page fits a model to real data in a few lines. Every model in GACELLE is a MATLAB class with the same two steps:
create an object with the acquisition parameters, then call ``estimate`` with the data, a mask and the fitting
options.

.. code-block:: matlab

    obj = gpuDTI(bval, bvec);                                 % 1. acquisition
    out = obj.estimate(data, mask, extraData, fitting);       % 2. fit (GPU)
    out.final.derived.FA                                      %    maps in out.final (askadam) or out.mean, ... (mcmc)

Before you start
----------------

* MATLAB R2022b or newer with the Parallel Computing and Deep Learning Toolboxes, and an NVIDIA GPU
  (see :ref:`installation`).
* Add GACELLE to the path once per session: ``addpath('/path/to/gacelle'); addpath_gacelle;``.

A complete example
------------------

The script below fits the diffusion tensor (:ref:`supportedmodels-dti`) to 5 slices of the public demo data set
ds006181 (downloaded to ``~/Downloads/ds006181`` on first use) and shows FA, MD and the direction-encoded colour FA.
The fit takes about a second on an NVIDIA L40S.

.. literalinclude:: ../../examples/quick_start.m
   :language: matlab

.. image:: _images/quick_start_dti.png
   :width: 100%

What happened
-------------

* ``gpuDTI(bval, bvec)`` stores the acquisition: b-values in ms/µm² and gradient directions. Units are the same in
  every class (see :ref:`gettingstarted-data-conventions`).
* ``estimate`` normalised the data, ran the automatic GPU memory manager (large volumes are fitted in partitions),
  fitted every voxel in the mask with the **askadam** solver (a GPU optimiser) and returned the maps in ``out.final``.
* Options not set in ``fitting`` take the class defaults. Each model page lists every option with its default.

Next steps
----------

* :ref:`gettingstarted-choosing` — which model and which solver for your data.
* :ref:`gettingstarted-data-conventions` — array shapes, units, normalisation, masks and ``extraData``.
* :ref:`supportedmodels-overview` — all model classes at a glance.
* Uncertainty: set ``fitting.solver = 'mcmc'`` for posterior samples instead of a point estimate (see the solver
  pages); spatial priors with ``fitting.mcmcClass = 'mcmc_bayes'`` (:ref:`mcmc-bayes`).
* Your own model: :ref:`tutorial-askadam_basic_tutorial` and :ref:`tutorial-writing_a_new_model`.
