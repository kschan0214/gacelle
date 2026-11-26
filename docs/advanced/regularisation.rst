.. _askadam-regularisation:

Regularisation (askadam)
========================

Because askadam fits all voxels in one problem, the loss can include terms that couple voxels (spatial
regularisation) or that encode prior knowledge (penalties). All of them are off by default.

Spatial total variation (generic)
---------------------------------

.. math::

    R(\theta) = \sum_k \lambda_k \, \frac{1}{N} \sum_{v \in M} \big\| \nabla \theta_{k}(v) \big\|_1

over the maps :math:`\theta_k` listed in ``regmap``, with forward differences scaled by the voxel size and restricted
to the mask.

.. list-table::
   :widths: 22 18 60
   :header-rows: 1

   * - Option
     - Default
     - Description
   * - ``fitting.lambda``
     - 0
     - weight(s), one per map in ``regmap`` (scalar or cell); 0 = off
   * - ``fitting.regmap``
     - per class
     - parameter map(s) to regularise, e.g. ``'MWF'``, ``{'ficvf'}`` (:ref:`askadam-class-defaults`)
   * - ``fitting.TVmode``
     - ``'2D'``
     - ``'2D'`` (in-plane) or ``'3D'``
   * - ``fitting.voxelSize``
     - [2 2 2]
     - voxel size in mm, scales the differences

Choosing ``lambda``: the TV term is added to the mean data loss of the normalised signal, so a useful ``lambda``
depends on the loss, the SNR and the protocol, and can change by orders of magnitude between data sets. Scan a few
values on a slab (e.g. ×3 steps) and judge by the maps and by the medians in a region of interest. TV acts within each
GPU memory partition. TV pulls each voxel towards its neighbours: it lowers noise but biases small structures and edges.

Model-specific regularisers and penalties
-----------------------------------------

.. list-table::
   :widths: 22 78
   :header-rows: 1

   * - Class
     - Option (see the model page)
   * - :ref:`gpuDKI <supportedmodels-dki>`
     - ``constraint`` (penalty on negative apparent diffusivity and kurtosis), joint TV of the kurtosis tensor
       (``TVtype = 'joint'``) and a **normalised** TV weight (``TVnormalise = true``: ``lambda`` × the median data loss
       of a pre-fit, so ``lambda`` means the same for any SNR or loss). See :ref:`dki-black-voxels`.
   * - :ref:`gpuMCRMWI <supportedmodels-mcrmwi>`
     - frequency prior from the hollow-cylinder fibre model, an R2*EW ≥ R2*IW penalty and Gaussian priors on chosen
       parameters (:ref:`supportedmodels-MCRMWI-priors`).
   * - :ref:`gpuNEXI <supportedmodels-nexi>`
     - ``regularisationType = 'prior'``: Gaussian prior on the ``regmap`` parameters (``extradata.mu``,
       ``extradata.sigma``) instead of TV.
   * - :ref:`gpuMEAxCaliberSMT <supportedmodels-meaxcalibersmt>`
     - ``lambdaR2cPrior``: penalty pulling the intrinsic axonal R2 (``R2c``) towards its nominal value.
   * - :ref:`gpuMAPMRI <supportedmodels-mapmri>`
     - the Laplacian regulariser is part of the model (weight by GCV); optional positivity penalty (experimental).

User-defined regulariser
------------------------

``askadam().optimisation`` accepts a regulariser function next to the forward model. Pass the two handles as a cell and
their extra inputs as a cell of two cells:

.. code-block:: matlab

    out = askadam().optimisation(data, mask, weights, pars0, fitting, ...
                                 {@myForward, @myRegulariser}, {{fwdArg1, fwdArg2}, {regArg1}});

    function loss = myRegulariser(pars, regArg1)
        % pars: struct of the current (physical) parameters, one field per modelParams entry
        loss = 0.1 * mean(abs(pars.R2star(:) - regArg1(:)));      % e.g. a penalty towards a reference map
    end

The returned scalar is added to the data loss at every iteration and differentiated automatically. A user regulariser
replaces the generic TV; call ``spatial_total_variation(pars, mask, fitting.lambda, fitting.regmap, fitting.TVmode,
fitting.voxelSize)`` inside it to keep TV as well. Model classes use this hook for their own penalties (e.g.
``gpuDKI``, ``gpuMAPMRI``).
