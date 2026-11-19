.. _supportedmodels-MCRMWI:
.. role::  raw-html(raw)
    :format: html

gpuMCRMWI
=========

MCR-MWI (Multi-Compartment Relaxometry Myelin Water Imaging) jointly fits a three-pool (myelin water, intra-, extra-axonal water) complex-valued signal model to variable flip angle, multi-echo GRE data, estimating myelin water fraction (MWF) alongside compartmental R1, R2*, frequency, and the myelin-to-intra/extra-axonal water exchange rate. Exchange is modelled via the Bloch-McConnell equations, evaluated either analytically or through a pretrained multilayer-perceptron (EPG-X) surrogate for speed. As with GRE-MWI, fibre geometry from diffusion MRI can optionally constrain the model through the same DIMWI hollow-cylinder fibre framework.

Reference: `Chan, K.-S., Marques, J.P., 2020. Multi-compartment relaxometry and diffusion informed myelin water imaging - Promises and challenges of new gradient echo myelin water imaging methods. NeuroImage 221, 117159. <https://doi.org/10.1016/j.neuroimage.2020.117159>`_

`Chan, K.-S., Chamberland, M., Marques, J.P., 2023. On the performance of multi-compartment relaxometry for myelin water imaging (MCR-MWI) - test-retest repeatability and inter-protocol reproducibility. NeuroImage 266, 119824. <https://doi.org/10.1016/j.neuroimage.2022.119824>`_

Chan, K.-S., Kim T.H., Bilgic B., Marques J.P., 2022. Semi-supervised learning for fast multi-compartment relaxometry myelin water imaging (MCR-MWI). In: Proceedings 30th Annual Meeting ISMRM, London, UK, 1639. (EPG-X neural-network acceleration used by ``fitting.isEPG``)

Usage
^^^^^

.. code-block::

    obj = gpuMCRMWI(te,tr,fa,fixed_params);
    [out] = obj.estimate( data, mask, extraData, fitting);

Model parameters
^^^^^^^^^^^^^^^^

.. literalinclude:: ../../MCRMWI/gpuMCRMWI.m
    :language: matlab
    :lines: 42-46

I/O overview
^^^^^^^^^^^^

``obj = gpuMCRMWI(te,tr,fa,fixed_params);``

+---------------------------+--------------------------------------------------------------------------------------------------------------+
| Input                     | Description                                                                                                  |
+===========================+==============================================================================================================+
| te                        | 1xNte echo time [s]                                                                                          |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| tr                        | repetition time [s]                                                                                          |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fa                        | 1xNfa flip angle vector [degree]                                                                             |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params              | Parameters to be fixed (Optional)                                                                            |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.x_i          | isotropic susceptibility of myelin [ppm], default = -0.1                                                     |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.x_a          | anisotropic susceptibility of myelin [ppm], default = -0.1                                                   |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.E            | exchange induced frequency shift [ppm], default = 0.02                                                       |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.rho_mw       | myelin water proton ratio, default = 0.36/0.86                                                               |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.B0           | main magnetic field strength [T], default = 3                                                                |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.B0dir        | main magnetic field direction, [x,y,z], default = [0;0;1]                                                    |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.t1_mw        | myelin (water) T1 [s], default = 234e-3                                                                      |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.thres_R2star | single-compartment R2* threshold used to refine the brain mask [1/s], default = 2                            |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fixed_params.thres_T1     | upper bound on fitted T1 used to refine the brain mask [s], default = 3.1                                    |
+---------------------------+--------------------------------------------------------------------------------------------------------------+

``[out] = obj.estimate( data, mask, extraData, fitting);``

+---------------------------+--------------------------------------------------------------------------------------------------------------+
| Input                     | Description                                                                                                  |
+===========================+==============================================================================================================+
| data                      | 5D VFA multi-echo GRE data, [x,y,z,te,fa]. Complex-valued if fitting.isComplex; magnitude otherwise.         |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| mask                      | 3D mask, [x,y,z]                                                                                             |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extraData                 | Structure array with additional data (Optional unless noted)                                                 |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extraData.b1              | 3D B1+ map [ratio], [x,y,z]                                                                                  |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extraData.freqBKG         | 3D/4D initial estimate of total field [Hz] (highly recommended), [x,y,z,fa]; defaults to zero                |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extraData.pini            | 3D initial estimate of B1 offset [rad] (highly recommended), [x,y,z]; auto-estimated if omitted              |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extraData.ff              | 3D/4D fibre fraction map, [x,y,z,Nfibre] (Required for DIMWI, i.e. any DIMWI.isFit* = false)                 |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extraData.theta           | 3D/4D angle between B0 and fibre orientation, [x,y,z,Nfibre] (DIMWI; derived from extraData.fo if omitted)   |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extraData.fo              | 4D/5D fibre orientation vector map, [x,y,z,Nfibre,3] (DIMWI; alternative to extraData.theta)                 |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| extraData.IWF             | 3D volume fraction Intracellular/(Intracellular+extracellular), [x,y,z] (Required if DIMWI.isFitIWF = false) |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting                   | Structure array for model parameter estimation (only class-specific options shown here)                      |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.solver            | Solver used for estimation, 'askadam' (default) | 'mcmc'. See note below.                                    |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.isComplex         | Fit complex-valued data (real+imaginary), true (default) | false. Auto-set to false for real-valued input.   |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.start             | Starting point method, 'prior' (default, closed-form) | 1xM parameters array                                 |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.isWeighted        | Weight the cost by echo intensity, true (default) | false                                                    |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.weightMethod      | Weighting method, '1stecho' (default) | 'norm'                                                               |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.weightPower       | Power order of the weight (default = 2)                                                                      |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.isFitExchange     | Myelin-water exchange rate (kIEWM) is a free parameter, default = true                                       |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.isEPG             | Use the pretrained EPG-X network instead of the analytical Bloch-McConnell solution. See note below.         |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.epgx_phase_ann    | Path to the pretrained EPG-X phase MLP .mat file. Default ships with GACELLE; see note below.                |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.epgx_mag_ann      | Path to the pretrained EPG-X magnitude MLP .mat file. Default ships with GACELLE; see note below.            |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.isMultiStep       | default = false. Present in check_set_default but not read elsewhere in this file; see note below.           |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.DIMWI             | Structure variable for DIMWI (diffusion-informed MWI) options                                                |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.DIMWI.isFitIWF    | 'IWF' is a free parameter, default = true                                                                    |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.DIMWI.isFitFreqMW | Myelin water frequency is a free parameter, default = true                                                   |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.DIMWI.isFitFreqIW | Intracellular water frequency is a free parameter, default = true                                            |
+---------------------------+--------------------------------------------------------------------------------------------------------------+
| fitting.DIMWI.isFitR2sEW  | Extracellular water R2* is a free parameter, default = true                                                  |
+---------------------------+--------------------------------------------------------------------------------------------------------------+

.. note::
   As of the 23 June 2026 update, ``gpuMCRMWI`` dispatches internally on ``fitting.solver``: the same object handles both the askAdam and MCMC solvers, and setting ``fitting.solver = 'mcmc'`` runs the MCMC path without needing a separate object. This contradicts a stale header comment in the source file ("Support askadam.m only!") left over from before the merge; the actual dispatch code in ``estimate()``, ``fit()``, and ``check_set_default()`` fully implements the MCMC branch, so the comment should not be relied on.

.. note::
   ``fitting.isEPG = true`` (default) replaces the analytical Bloch-McConnell exchange solution with a pretrained multilayer-perceptron surrogate (``fitting.epgx_phase_ann`` / ``fitting.epgx_mag_ann``) for speed. Both network paths are loaded unconditionally inside ``fit()`` regardless of ``fitting.isEPG``, so the files must exist even if you set ``isEPG = false``; the GACELLE-shipped defaults point to ``EPGXgen_net/MCRMWI_MLP_EPGX_RFphase50_T1M234_{phase,magn}.mat`` relative to the class file.

.. note::
   ``fitting.isMultiStep`` defaults to ``false`` and is set in ``check_set_default``, but no other code in this file reads it. It currently has no effect; treat it as reserved rather than functional until confirmed otherwise.

.. _supportedmodels-MCRMWI-priors:

Optional priors (askAdam)
^^^^^^^^^^^^^^^^^^^^^^^^^

Three opt-in regularisers help with the weakly determined parameters of MCR-MWI: a prior on the compartmental frequencies from the hollow-cylinder fibre model (HCFM), a penalty that keeps the extra-cellular water R2* at or above the intra-axonal water R2*, and a Gaussian prior on chosen parameters with data-driven or user-given centres. All are off by default (``lambda = 0``), and the output is then identical to a fit without these options. They work with the askAdam solver only; with ``fitting.solver = 'mcmc'`` a non-zero ``lambda`` stops with the error ``gpuMCRMWI:priorAskadamOnly``.

With either prior on, the askAdam loss becomes

.. math::

   \mathcal{L} = \mathcal{L}_\mathrm{fidelity} + \mathcal{L}_\mathrm{TV} + \mathcal{L}_\mathrm{HCFM} + \mathcal{L}_\mathrm{order} + \mathcal{L}_\mathrm{Gauss},

where :math:`\mathcal{L}_\mathrm{TV}` is the usual total-variation term (only if ``fitting.lambda > 0``). Each prior term is an average over the fitted voxels, like the fidelity term, so its weight does not depend on the number of voxels.

HCFM frequency prior
""""""""""""""""""""

In the HCFM (Wharton & Bowtell, 2012), the frequency shifts of myelin water and intra-axonal water relative to extra-cellular water depend on the angle :math:`\theta` between the fibre and B0, the g-ratio :math:`g`, the isotropic and anisotropic susceptibility of myelin (:math:`\chi_i`, :math:`\chi_a`) and an exchange term :math:`E` (all in ppm). With :math:`s = \sin^2\theta`,

.. math::

   f_\mathrm{MW}(s,g) = \frac{\chi_i}{2}\left(\frac{2}{3} - s\right) + \frac{\chi_a}{2}\left(c_1 s - \frac{1}{3}\right) + E,
   \qquad
   f_\mathrm{IW}(s,g) = \frac{3\chi_a}{4}\, s \, \ln\frac{1}{g},

   c_1 = \frac{1}{4} - \frac{3}{2}\,\frac{g^2}{1-g^2}\,\ln\frac{1}{g^2}.

DIMWI (``fitting.DIMWI.isFitFreqMW/IW = false``) replaces ``freqMW`` and ``freqIW`` by these predictions. The prior instead keeps them free and pulls them towards the predictions with a Gaussian penalty:

.. math::

   \mathcal{L}_\mathrm{HCFM} = \lambda_\mathrm{HCFM}\; \frac{1}{N_v}\sum_{v}
   \left[ \frac{(\mathrm{freqMW}_v - \bar f_{\mathrm{MW},v})^2}{\sigma^2_{\mathrm{MW},v}}
        + \frac{(\mathrm{freqIW}_v - \bar f_{\mathrm{IW},v})^2}{\sigma^2_{\mathrm{IW},v}} \right].

The g-ratio is computed at every iteration from the current MWF and IWF, as in the forward model: :math:`g = \sqrt{V_a/(V_a+V_m)}` with :math:`V_a = (1-\mathrm{MWF})\,\mathrm{IWF}` and :math:`V_m = \mathrm{MWF}/\rho_\mathrm{MW}`, limited to [0.05, 0.99]. The centre :math:`\bar f` and the width :math:`\sigma` depend on the source of the fibre orientation:

* **Orientation-averaged** (``isFibreOrientation = false``, default, no extra input). For fibres oriented isotropically, :math:`s` has mean 2/3 and variance 4/45. The centre is the prediction at :math:`s = 2/3`. The spread over orientations is added to the variance: :math:`(\partial f/\partial s)^2 \cdot 4/45`.
* **Measured orientation** (``isFibreOrientation = true``). Fibre angles :math:`\theta_k` and fractions :math:`w_k` (normalised to sum to 1) come from ``extraData.theta`` (or ``extraData.fo``) and ``extraData.ff``, as for DIMWI, for example from bedpostX. The centre is :math:`\bar f = \sum_k w_k f(s_k, g)`. The spread between the fibre populations, :math:`\sum_k w_k (f(s_k,g) - \bar f)^2`, is added to the variance.

The variance also includes the uncertainty of the HCFM constants, propagated to the frequency, and a floor :math:`\sigma_\mathrm{min}` for the model error:

.. math::

   \sigma^2_\mathrm{MW} = \sigma^2_\mathrm{min}
     + \left(\frac{\partial f_\mathrm{MW}}{\partial\chi_i}\delta\chi_i\right)^2
     + \left(\frac{\partial f_\mathrm{MW}}{\partial\chi_a}\delta\chi_a\right)^2
     + \delta E^2 + \text{(orientation spread)},
   \qquad
   \sigma^2_\mathrm{IW} = \sigma^2_\mathrm{min}
     + \left(\frac{\partial f_\mathrm{IW}}{\partial\chi_a}\delta\chi_a\right)^2 + \text{(orientation spread)},

with :math:`\partial f_\mathrm{MW}/\partial\chi_i = (2/3 - s)/2`, :math:`\partial f_\mathrm{MW}/\partial\chi_a = (c_1 s - 1/3)/2` and :math:`\partial f_\mathrm{IW}/\partial\chi_a = (3/4)\, s \ln(1/g)`, evaluated at the (weighted) :math:`s`. The default uncertainties, :math:`\delta\chi_i = \delta\chi_a = 0.03` ppm and :math:`\delta E = 0.015` ppm, cover the two best-fitting HCFM parameter sets reported by Wharton & Bowtell (2012, Tables 2 and 3: :math:`\chi_i` −0.1 or −0.06 ppm, :math:`\chi_a` −0.1 or −0.12 ppm, :math:`E` 0.02 or 0.01 ppm). Note that the ± values reported in that paper are the step sizes of their parameter search, not confidence intervals. At 3 T, with g = 0.8, these defaults give :math:`\sigma_\mathrm{MW} \approx` 2.4–3.2 Hz and :math:`\sigma_\mathrm{IW} \approx` 0–0.6 Hz, depending on the angle. :math:`\sigma_\mathrm{min}` (default 0.5 Hz) keeps the intra-axonal width non-zero for fibres parallel to B0. The constants :math:`\chi_i`, :math:`\chi_a`, :math:`E` and :math:`\rho_\mathrm{MW}` are those of the object (``fixed_params``).

If DIMWI fixes one of the two frequencies, only the free one is penalised. If ``DIMWI.isFitIWF = false``, the g-ratio uses ``extraData.IWF``.

R2*EW ≥ R2*IW penalty
"""""""""""""""""""""

The intra-axonal and extra-cellular water pools differ in the model mainly by their frequency and R2*, so the fit can swap the two pools: IWF becomes 1 − IWF and the two R2* values exchange. A one-sided quadratic penalty enforces the expected order, R2*EW ≥ R2*IW:

.. math::

   \mathcal{L}_\mathrm{order} = \lambda_\mathrm{order}\; \frac{1}{N_v}\sum_v \max\left(0,\; R_{2,\mathrm{IW},v}^* - R_{2,\mathrm{EW},v}^*\right)^2 \qquad (R_2^* \text{ in } \mathrm{s}^{-1}).

The penalty is zero in voxels that already follow the order. It is ignored (with a warning) if ``DIMWI.isFitR2sEW = false``, because the model then sets R2*EW equal to R2*IW.

Gaussian prior
""""""""""""""

A Gaussian prior pulls the parameters in ``fitting.GaussianPrior.params`` (default R2*MW and the exchange rate k) towards a centre :math:`\mu` with width :math:`\sigma`, both in physical units and possibly different in every voxel:

.. math::

   \mathcal{L}_\mathrm{Gauss} = \lambda_\mathrm{Gauss} \sum_{p} \frac{1}{N_v}\sum_v \left(\frac{\theta_{p,v} - \mu_{p,v}}{\sigma_{p,v}}\right)^2 .

The centre and width come from one of two sources (``fitting.GaussianPrior.mode``):

* **Data-driven** (``'data'``, default). ``estimate`` fits the data twice. Pass 1 is the fit without the Gaussian prior (all other options, including the HCFM prior and the order penalty, as set). For each penalised parameter, the centre is the median and the width 1.4826 times the median absolute deviation of the pass-1 map over the mask. If ``extraData.priorLabels`` (a 3D label map, e.g. tissue classes) is given, there is one centre and width per label value; a label with fewer than ``minVoxels`` voxels (default 100) uses the global values. The width is at least 0.1% of the fitting range. Pass 2 is the fit with the prior. ``out.GaussianPrior`` reports the centres, widths and voxel counts per label, and ``out.firstPass`` keeps the pass-1 result. The fitting time doubles.
* **User centres** (``'user'``). The centre and width are scalars in ``fitting.GaussianPrior.mu.<param>`` and ``fitting.GaussianPrior.sd.<param>``, or maps in ``extraData.GaussianPriorMu<param>`` and ``extraData.GaussianPriorSD<param>`` (maps take precedence). Defaults: R2*MW 100 ± 17 s\ :sup:`-1` (T2*MW 10 ms) and k 2 ± 1 s\ :sup:`-1`; any other parameter needs its own centre and width.

S0, ``dfreqBKG`` and ``dpini`` cannot be penalised.

Options
"""""""

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Option
     - Description
   * - ``fitting.HCFMprior.lambda``
     - Weight of the HCFM frequency prior, :math:`\lambda_\mathrm{HCFM}`. Default 0 (off).
   * - ``fitting.HCFMprior.isFibreOrientation``
     - ``false`` (default): orientation-averaged prior, no extra input. ``true``: use ``extraData.theta`` (or ``extraData.fo``) and ``extraData.ff``.
   * - ``fitting.HCFMprior.dchi_i``
     - Uncertainty of :math:`\chi_i` [ppm]. Default 0.03.
   * - ``fitting.HCFMprior.dchi_a``
     - Uncertainty of :math:`\chi_a` [ppm]. Default 0.03.
   * - ``fitting.HCFMprior.dE``
     - Uncertainty of :math:`E` [ppm]. Default 0.015.
   * - ``fitting.HCFMprior.sigmaMin``
     - Floor of the prior width [Hz]. Default 0.5.
   * - ``fitting.R2sEWgeIW.lambda``
     - Weight of the R2*EW ≥ R2*IW penalty, :math:`\lambda_\mathrm{order}`. Default 0 (off).
   * - ``fitting.GaussianPrior.lambda``
     - Weight of the Gaussian prior, :math:`\lambda_\mathrm{Gauss}`. Default 0 (off).
   * - ``fitting.GaussianPrior.mode``
     - ``'data'`` (default): centres from a first fit without the prior. ``'user'``: centres given by the user.
   * - ``fitting.GaussianPrior.params``
     - Penalised parameters. Default ``{'R2sMW','kIEWM'}``.
   * - ``fitting.GaussianPrior.mu.<param>``, ``.sd.<param>``
     - ``'user'`` mode: centre and width (physical units). Defaults R2sMW 100 / 17 s\ :sup:`-1`, kIEWM 2 / 1 s\ :sup:`-1`.
   * - ``fitting.GaussianPrior.minVoxels``
     - ``'data'`` mode: labels with fewer voxels use the global centre. Default 100.
   * - ``extraData.priorLabels``
     - ``'data'`` mode: 3D label map, one centre and width per label value.
   * - ``extraData.GaussianPriorMu<param>``, ``extraData.GaussianPriorSD<param>``
     - ``'user'`` mode: 3D centre and width maps (override the scalars).

Choosing lambda
"""""""""""""""

The fidelity term is a weighted mean residual of data normalised by ``estimate`` (by the 98th percentile of the DESPOT1 M0). Its final value is therefore of the same order across datasets: about 5e-4 for the in vivo data below, as reported by ``out.final.loss_fidelity``. The prior weights are best set relative to the fidelity loss of an unregularised fit:

* HCFM prior: :math:`\lambda_\mathrm{HCFM}` of 0.01–0.1 times the fidelity loss. Even 0.01 brings the frequencies most of the way to the HCFM prediction. Larger values change little further but increase the cost in fit.
* Order penalty: :math:`\lambda_\mathrm{order}` of about the fidelity loss itself. On the in vivo data below, this halved the fraction of swapped voxels and increased the fitting residual by only 0.3%.
* Gaussian prior: :math:`\lambda_\mathrm{Gauss}` of about 0.01 times the fidelity loss (tested). Because the widths are in physical units, this already makes the penalised parameters follow the prior closely where the data say little about them.

``out.final.loss_reg`` reports the sum of the prior terms.

What to expect
""""""""""""""

We tested the priors on in vivo data from one subject on a 3T Prisma: three VFA protocols (TR 38/50/55 ms) in one session and a repeat session of one protocol, with fibre orientations from bedpostX. MWF, IWF and the other maps were compared across protocols and between sessions.

* **Frequencies.** Without a prior, freqMW in white matter was about 4 Hz against an HCFM prediction of about 9 Hz, and freqIW was about −3.5 Hz against −1.3 Hz. Any prior brings them to the prediction, at a cost of 3–7% in fit. Only the measured-orientation prior keeps the orientation contrast in freqMW; the orientation-averaged prior makes freqMW nearly uniform.
* **MWF.** Slightly more repeatable with the orientation-averaged prior (scan–rescan median absolute difference 1.33 → 1.11 percentage points in white matter, ICC 0.59 → 0.65), with less gain for the measured-orientation prior. MWF is about 0.3–0.5 percentage points lower than without the prior. The prior did not reduce the systematic differences between protocols.
* **IWF.** Gains spatial contrast, but this contrast was **less** repeatable than the nearly flat IWF of the unregularised fit (scan–rescan median absolute difference about 6 → 11–12 percentage points). Do not use the HCFM prior to obtain IWF or the g-ratio.
* **Order penalty.** The HCFM prior alone does not separate the two pools: voxels with R2*IW > R2*EW were 18% without a prior and 22% with the orientation-averaged prior. Adding the order penalty, with :math:`\lambda_\mathrm{order}` equal to the fidelity loss, reduced them to 11%.

The Gaussian prior was tested on a second in vivo dataset (one subject, 3T, five flip angles, a 16-slice slab) and on phantoms simulated from it, with :math:`\lambda_\mathrm{Gauss}` = 0.01 times the fidelity loss:

* **MWF.** With data-driven centres, the median MWF per tissue changed by at most 0.2 percentage points in vivo, and bias and RMSE against the truth were unchanged in the phantoms.
* **Penalised parameters.** Where the data say little about them, the penalised parameters follow the prior: with data-driven centres the interquartile range of R2*MW in white matter shrank from 54–71 s\ :sup:`-1` to 57–60 s\ :sup:`-1`. The maps of penalised parameters then show mostly the prior.
* **Labels.** Without labels, the single centre of k lies between grey and white matter and pulls both towards it (white-matter k 2.7 → 2.3 s\ :sup:`-1` in vivo; phantom RMSE 0.52 → 0.60 s\ :sup:`-1`). With tissue labels each tissue keeps its own level (white matter 2.9 s\ :sup:`-1`; phantom RMSE 0.47 s\ :sup:`-1`). Use labels with the data-driven mode.
* **IWF.** In the phantoms the free fit returned its start value of IWF, so a data-driven IWF centre reflects the start, not the data. IWF is therefore not penalised by default.
* **Data-driven centres** inherit any bias of the first fit, including bias from a mismatch between model and data.
* **User centres** pull the penalised parameters towards the given values. Choose centres that suit the protocol and field strength.

These results come from one subject per dataset and one scanner each. Check them on your own data before relying on any of the priors.

Example:

.. code-block:: matlab

    fitting = struct('solver','askadam');
    fitting.HCFMprior.lambda             = 5e-5;    % ~0.1 x fidelity loss of an unregularised fit
    fitting.HCFMprior.isFibreOrientation = false;   % orientation-averaged: no diffusion data needed
    fitting.R2sEWgeIW.lambda             = 5e-4;    % ~1 x fidelity loss
    out = gpuMCRMWI(te,tr,fa,fixed_params).estimate(data, mask, extraData, fitting);

    % with measured fibre orientations, e.g. from bedpostX (angles in rad, fractions)
    fitting.HCFMprior.isFibreOrientation = true;
    extraData.theta = theta;   % [x,y,z,Nfibre]
    extraData.ff    = ff;      % [x,y,z,Nfibre]

    % Gaussian prior on R2*MW and k, centres from a first fit, one per tissue label
    fitting.GaussianPrior.lambda = 5e-6;          % ~0.01 x fidelity loss
    fitting.GaussianPrior.mode   = 'data';
    extraData.priorLabels        = tissueLabels;  % [x,y,z], e.g. 1 cortical GM, 2 deep GM, 3 WM
    out = gpuMCRMWI(te,tr,fa,fixed_params).estimate(data, mask, extraData, fitting);
    out.GaussianPrior.mu.R2sMW                    % centre per label

    % or user centres (defaults R2*MW 100 +/- 17 1/s, k 2 +/- 1 1/s)
    fitting.GaussianPrior.mode = 'user';
    fitting.GaussianPrior.mu.R2sMW = 80;  fitting.GaussianPrior.sd.R2sMW = 20;

Reference: `Wharton, S., Bowtell, R., 2012. Fiber orientation-dependent white matter contrast in gradient echo MRI. PNAS 109, 18559–18564. <https://doi.org/10.1073/pnas.1211075109>`_

``estimate()`` also runs GACELLE's automatic GPU memory manager (``utils.find_optimal_segment_3D``) transparently, segmenting large volumes if required. See `Automatic GPU Memory Management <https://gacelle.readthedocs.io/en/latest/advanced/automatic_memory_management.html>`_ for the relevant ``fitting.autoMemManage``, ``fitting.NSegmentUser``, and ``fitting.segmentOverlap`` options.

Example
^^^^^^^

Example script for noise propagation:

.. literalinclude:: ../../MCRMWI/demo_gpuMCRMWI_noisePropagation.m
    :language: matlab

Example script for in vivo data:

.. literalinclude:: ../../MCRMWI/demo_gpuMCRMWI_invivo.m
    :language: matlab
