.. _gettingstarted-data-conventions:

Data conventions
================

All model classes follow the same conventions for array shapes, units, normalisation and optional inputs. Getting
these right avoids most fitting problems.

Array shapes
------------

.. list-table::
   :widths: 22 30 48
   :header-rows: 1

   * - Input
     - Shape
     - Notes
   * - ``data``
     - ``[nx, ny, nz, Nmeas]`` (5D for some classes, e.g. multi-flip-angle GRE: ``[nx, ny, nz, Necho, Nfa]``)
     - The first three dimensions are always spatial. **Single-slice data must be** ``[nx, ny, 1, Nmeas]``:
       ``[nx, ny, Nmeas]`` is read as a volume with ``Nmeas`` slices (the MCMC solver stops with
       ``mcmc:forwardSize`` in that case).
   * - ``mask``
     - ``[nx, ny, nz]``, logical
     - Only voxels in the mask are fitted; outputs are zero outside. Keep the background out: it slows the fit and
       can distort the loss normalisation.
   * - ``extraData``
     - struct, fields ``[nx, ny, nz]`` (or ``[nx, ny, nz, N]``)
     - Per-voxel inputs (field maps, B1, fixed diffusivities, noise maps, tissue labels). Use ``[]`` when not needed.
       See the model page for the fields each class reads.
   * - ``pars0`` (optional)
     - struct, one field per model parameter, ``[nx, ny, nz]``
     - Starting point; overrides ``fitting.start``.

Units
-----

.. list-table::
   :widths: 30 25 45
   :header-rows: 1

   * - Quantity
     - Unit
     - Example
   * - b-value
     - ms/µm²
     - 1000 s/mm² = 1 ms/µm² (divide the scanner b-values by 1000)
   * - Diffusivity
     - µm²/ms
     - free water at 37 °C ≈ 3 µm²/ms
   * - Diffusion times Δ, δ
     - ms
     -
   * - Echo time, repetition time
     - s
     - TE = 5 ms → ``0.005``
   * - Relaxation rates (R1, R2*), exchange rates
     - 1/s
     -
   * - Flip angle
     - degree
     -
   * - Frequency shifts (GRE myelin water models)
     - ppm
     -
   * - Phase offsets, fibre angles (θ, φ)
     - rad
     -
   * - Lengths (radii, displacements)
     - µm
     - axon radius, soma radius, MAP-MRI MSD (µm²)

Signal normalisation and S0
---------------------------

Most classes rescale the data before fitting, so that the same bounds, step sizes and loss scale work for any scanner
and receiver gain:

* diffusion models: per voxel, by the mean signal at the lowest b-value (returned as ``out.signalScale``);
* GRE models: one scale for the volume, the 98th percentile of the masked signal.

Amplitude parameters are returned **in data units**: ``S0`` for DTI, DKI, IVIM, NODDI and MAP-MRI
(``out.S0Units = 'data'``), ``M0`` for the R2* classes, ``S0`` for the myelin water classes. Models fitted to
normalised spherical means (SANDI, NEXI, AxCaliberSMT, mcmicro) have no amplitude parameter. Noise maps passed in
``extraData.noiseSigma`` are given in input-data units; the classes rescale them with the data.

Magnitude, real and complex data
--------------------------------

* Magnitude data are the default everywhere. At low SNR the Rician noise floor biases the fit; use real-valued
  (phase-corrected) data where available, or the Rician likelihoods of ``mcmc_bayes`` (:ref:`mcmc-bayes`).
* Real-valued data with negative values are used as measured by the diffusion tensor classes (DTI, DKI) and by
  ``gpuR2starMapping`` with ``fitting.signalMode = 'real'``.
* The GRE myelin water classes fit complex data (magnitude and phase) by default.

Large volumes and partitions
----------------------------

``estimate`` checks the free GPU memory and, if the volume does not fit, splits it into partitions that are fitted one
after another (:ref:`automatic_memory_management`). Results are the same as one fit for voxel-wise models.
Two exceptions: spatial regularisation (TV) acts within each partition, and priors that couple voxels
(``mcmc_bayes`` population and spatial priors) need the whole volume in one partition — the class stops with
``<Class>:singleSegment`` otherwise; fit a slab instead.

One object per fit
------------------

``fit`` adapts the object's parameter list to the solver (e.g. it adds the ``noise`` parameter for MCMC). Create a
new object for each fit with a different solver or option set: ``out = gpuDTI(bval, bvec).estimate(...)``.
