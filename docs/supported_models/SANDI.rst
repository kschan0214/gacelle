.. _supportedmodels-SANDI:
.. role::  raw-html(raw)
    :format: html

gpuSANDI
========

SANDI (Soma And Neurite Density Imaging) estimates apparent soma radius and signal fraction alongside neurite density and extracellular diffusivity from the spherical mean of multi-shell diffusion MRI. It models the signal as three compartments: restricted diffusion within spherical somas (of fixed, user-supplied intrinsic diffusivity), stick-like diffusion within neurites, and hindered isotropic diffusion in the extracellular space.

Reference: `Palombo, M., Ianus, A., Guerreri, M., Nunes, D., Alexander, D.C., Shemesh, N., Zhang, H., 2020. SANDI: A compartment-based model for non-invasive apparent soma and neurite imaging by diffusion MRI. NeuroImage 215, 116835. <https://doi.org/10.1016/j.neuroimage.2020.116835>`_

Usage
^^^^^

.. code-block::

    obj = gpuSANDI(b, ldelta, BDelta, Ds, varargin);
    [out] = obj.estimate( data, mask, extradata, fitting, pars0);

Model parameters
^^^^^^^^^^^^^^^^

.. literalinclude:: ../../SANDI/gpuSANDI.m
    :language: matlab
    :lines: 25-29

I/O overview
^^^^^^^^^^^^

``obj = gpuSANDI(b, ldelta, BDelta, Ds, varargin);``

+---------------------------+--------------------------------------------------------------------------------------------------------------+
| Input                     | Description                                                                                                  |
+===========================+==============================================================================================================+
| b                         | 1xNshell b-values vector [ms/um2]                                                                            |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| ldelta                    | 1xNshell gradient pulse duration, same size as 'b' [ms]                                                      |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| BDelta                    | 1xNshell diffusion time, same size as 'b' [ms]                                                               |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| Ds                        | Fixed intrinsic diffusivity of soma [um2/ms] (not fitted; a scalar constant, not a per-voxel map)            |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| varargin{1}               | Number of gradient directions per shell, same size as 'b' (Optional, default = 1 per shell)                  |
+---------------------------+--------------------------------------------------------------------------------------------------------------+

``[out] = obj.estimate( data, mask, extradata, fitting, pars0);``

+---------------------------+--------------------------------------------------------------------------------------------------------------+
| Input                     | Description                                                                                                  |
+===========================+==============================================================================================================+
| data                      | 4D DWI, [x,y,z,dwi], full acquisition or rotationally invariant (l=0) signal                                 |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| mask                      | 3D mask, [x,y,z]                                                                                             |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extradata                 | Structure array with additional data (Optional unless noted)                                                 |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extradata.bval            | 1D b-values [1xdwi], same order as 'data' [ms/um2] (Optional, only if 'data' is full acquisition)            |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extradata.bvec            | 2D b-vector [3xdwi], same order as 'data' (Optional, only if 'data' is full acquisition)                     |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extradata.ldelta          | 1D gradient pulse duration [1xdwi], same order as 'data' [ms] (Optional, only if 'data' is full acquisition) |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extradata.BDELTA          | 1D diffusion time [1xdwi], same order as 'data' [ms] (Optional, only if 'data' is full acquisition)          |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting                   | Structure array for model parameter estimation (only class-specific options shown)                           |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.solver            | Solver used for estimation, 'askadam' (default) | 'mcmc'                                                     |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.start             | Starting point method, 'likelihood' (default) | 1xM parameters array                                         |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.pulseType         | Gradient pulse approximation for the restricted soma signal, 'wide' (default) | 'narrow'                     |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.lmax              | Forced to 0 regardless of input; setting > 0 raises a warning and is ignored. See note below.                |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.model             | 'standard' (default, 5 parameters) | 'clinical' (Da, De not fitted; see "Clinical SANDI" below)              |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.clinicalDa        | Fixed intra-neurite axial diffusivity of the clinical model [um2/ms] (default 1.85)                          |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.clinicalD0        | Free diffusivity of the clinical extracellular relation [um2/ms] (default 3)                                 |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| pars0                     | Structure array of starting points, one field per model parameter, same spatial size as 'data' (Optional)    |
+---------------------------+--------------------------------------------------------------------------------------------------------------+

.. note::
   ``fitting.lmax`` only accepts ``0``: ``check_set_default`` overwrites any input value to ``0`` and issues a warning ("Higher order rotationally invariant model is not yet supported") if you set it above zero. Only the l=0 (orientation-averaged) rotational invariant is fitted; there is currently no l=2/anisotropy term for this model, unlike ``gpuNEXI``.

.. note::
   ``fitting.pulseType`` selects between the wide-pulse and narrow-pulse (Neuman) approximations for restricted diffusion within the spherical soma compartment; it has no effect on the neurite or extracellular compartments, which use the standard stick and isotropic-Gaussian signal forms regardless of this setting.

``estimate()`` also runs GACELLE's automatic GPU memory manager (``utils.find_optimal_segment_3D``) transparently, segmenting large volumes if required. See `Automatic GPU Memory Management <https://gacelle.readthedocs.io/en/latest/advanced/automatic_memory_management.html>`_ for the relevant ``fitting.autoMemManage``, ``fitting.NSegmentUser``, and ``fitting.segmentOverlap`` options.

Clinical SANDI
^^^^^^^^^^^^^^

``fitting.model = 'clinical'`` fits the reduced model of Lee et al. (2026) for clinical scanners (b up to about 6 ms/µm², long diffusion times), where the five-parameter fit is poorly determined. Only three parameters are fitted: ``Rs`` (bounds narrowed to 1–12 µm), ``fs`` and ``f``. The intra-neurite axial diffusivity is fixed (``fitting.clinicalDa``, default 1.85 µm²/ms) and the extracellular diffusivity is tied to the volume fractions,

.. math::

   D_e = D_0 \left(\frac{f_e}{1-f_n}\right)^{1/2} \left(\frac{f_e}{1-f_s}\right)^{2/3},

with :math:`f_n = (1-f_s)f` the neurite fraction, :math:`f_e = (1-f_s)(1-f)` the extracellular fraction and :math:`D_0` = ``fitting.clinicalD0`` (default 3 µm²/ms), after Lee H-H et al. (2026). The soma diffusivity is the ``Ds`` given to the constructor; the clinical protocol uses 2 µm²/ms (``gpuSANDI(b, ldelta, BDelta, 2)``).

Besides ``Rs``, ``fs`` and ``f``, the output has the derived maps ``fneurite``, ``fextra``, ``De`` and ``Da`` (constant), for both solvers. The authors fit the model with a random forest trained on simulations; GACELLE fits the same forward model with askAdam or MCMC instead, so the results are not expected to be identical.

.. code-block:: matlab

    obj = gpuSANDI(b, ldelta, BDelta, 2);
    fitting = struct('solver', 'askadam', 'model', 'clinical');
    out = obj.estimate(dwi, mask, extraData, fitting);

References: `Lee, H., et al., 2026. Clinical SANDI. Magn Reson Med. <https://doi.org/10.1002/mrm.70563>`_; `Lee, H.-H., et al., 2026. Magn Reson Med. <https://doi.org/10.1002/mrm.70490>`_ (extracellular diffusivity relation). Reference implementation: https://github.com/hansollee9/clinical.

Example
^^^^^^^

Example script for noise propagation:

.. literalinclude:: ../../SANDI/demo_gpuSANDI_NoisePropagation.m
    :language: matlab

Example script for in vivo data:

.. literalinclude:: ../../SANDI/demo_invivo.m
    :language: matlab

Bayesian priors (experimental)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With ``fitting.solver = 'mcmc'`` and ``fitting.mcmcClass = 'mcmc_bayes'``, ``gpuSANDI`` can be fitted with a hierarchical (population) prior and a spatial prior. The coupled priors need the whole volume in one GPU call. See :ref:`mcmc-bayes`.

Example script for in vivo data with the hierarchical prior (BSP) and the hierarchical + spatial prior:

.. literalinclude:: ../../SANDI/demo_gpuSANDI_invivo_bayes.m
    :language: matlab
