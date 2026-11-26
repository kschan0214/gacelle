.. _gettingstarted-troubleshooting:

Troubleshooting and FAQ
=======================

Common problems
---------------

.. list-table::
   :widths: 35 65
   :header-rows: 1

   * - Symptom
     - Cause and fix
   * - Single-slice data gives wrong maps or ``mcmc:forwardSize``
     - Single-slice data must be ``[nx, ny, 1, Nmeas]``. ``[nx, ny, Nmeas]`` is read as a volume with ``Nmeas``
       slices. Use ``permute(data, [1 2 4 3])`` or ``reshape``.
   * - askadam stops after a few iterations and the maps equal the starting point
     - ``fitting.tol`` is an absolute loss threshold. With ``'L2'`` at high SNR the loss starts below it. Set
       ``fitting.tol = 0`` (the diffusion tensor, NODDI and MAP-MRI classes already do). See :ref:`askadam-convergence`.
   * - Results differ between a slab and the whole brain
     - Spatial regularisation (TV) acts within each memory partition, and the Adam epsilon depends on the number of
       voxels. Use ``fitting.adamupdateEpsilonScaling = 'voxel'`` (:ref:`askadam-convergence-epsilon`) or fit one
       partition (``fitting.autoMemManage``, :ref:`automatic_memory_management`).
   * - ``<Class>:singleSegment``
     - A ``mcmc_bayes`` prior couples voxels and the volume does not fit in GPU memory at once. Fit a slab.
   * - Second fit with the same object fails or behaves oddly
     - ``fit`` adapts the object's parameter list to the solver. Create a new object for each fit.
   * - MCMC chains do not move (posterior SD near zero)
     - Many coupled parameters (e.g. MAP-MRI, MCR-MWI): use ``adaptStepSize`` and ``adaptCovariance``
       (:ref:`mcmc-sampler-options`) and check ``out.diagnostics.rhat``.
   * - Dark (black) voxels in kurtosis maps
     - See :ref:`dki-black-voxels`: use the DKI constraint, optionally with the joint TV.
   * - ``struct('params', {'a','b'})`` creates two structs
     - MATLAB builds a struct array from a cell value. Write ``struct('params', {{'a','b'}})`` for a cell field.
   * - Out of GPU memory
     - The memory manager partitions the volume automatically; if another job shares the GPU, set the number of
       partitions yourself (``fitting.NSegmentUser``).

Writing your own forward model
------------------------------

* Avoid divisions by zero, which make gradients explode: clamp the denominator, e.g. ``a = max(a, 1e-8);``.
* MCMC: ``arrayfun`` on ``gpuArray`` inputs runs element-wise on the GPU and can be much faster. On the CPU
  ``arrayfun`` does not broadcast, on the GPU it does, so test MCMC forward models with ``gpuArray`` inputs.
* Use single precision (see the `MATLAB GPU performance guide
  <https://www.mathworks.com/help/parallel-computing/measure-and-improve-gpu-performance.html>`__).
* The forward model must return ``[Nmeas, Nvoxel]`` (for the ensemble sampler ``[Nmeas, Nvoxel, Nwalker]``).
* Keep the data in range: exclude outlier voxels from the mask and normalise the signal.

See :ref:`tutorial-writing_a_new_model`.
