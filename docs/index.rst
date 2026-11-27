GACELLE Documentation
=====================

.. image:: getting_started/_images/gacelle_logo.png
   :width: 220px
   :align: center

*GACELLE* (GPU-AcCELerated toolbox for high-throughput multi-dimensionaL quantitative parameter Estimation) is a
MATLAB toolbox for fast, voxel-wise quantitative MRI parameter estimation on the GPU. It provides two solvers — **askadam**, a gradient-based
optimiser that fits all voxels at once and supports spatial regularisation, and **mcmc**, Markov chain Monte Carlo
sampling of each voxel's posterior (with experimental population and spatial priors in ``mcmc_bayes``) — and a
library of ready-to-use model classes for relaxometry, myelin water imaging, diffusion MRI and QSM.

New here? Start with :ref:`gettingstarted-quick-start`, then :ref:`gettingstarted-choosing`.

.. toctree::
   :maxdepth: 1
   :caption: Getting started
   :name: sec-getstart

   installation/installation
   getting_started/introduction
   getting_started/quick_start
   getting_started/data_conventions
   getting_started/choosing
   getting_started/output_handling
   getting_started/troubleshooting
   getting_started/Release-note

.. toctree::
   :maxdepth: 1
   :caption: Models
   :name: sec-models

   supported_models/overview

.. toctree::
   :maxdepth: 1
   :caption: Models: relaxometry and myelin water (GRE)
   :name: sec-models-gre

   supported_models/R2starMapping
   supported_models/JointR1R2star
   supported_models/GREMWI
   supported_models/MCRMWI

.. toctree::
   :maxdepth: 1
   :caption: Models: diffusion signal representations
   :name: sec-models-dsr

   supported_models/DTI
   supported_models/DKI
   supported_models/IVIM
   supported_models/MAPMRI

.. toctree::
   :maxdepth: 1
   :caption: Models: diffusion microstructure
   :name: sec-models-micro

   supported_models/NODDI
   supported_models/SANDI
   supported_models/SANDIX
   supported_models/eSANDIX
   supported_models/NEXI
   supported_models/AxCaliberSMT
   supported_models/MEAxCaliberSMT
   supported_models/mcmicro

.. toctree::
   :maxdepth: 1
   :caption: Models: QSM
   :name: sec-models-qsm

   supported_models/PDF
   supported_models/mcTFI

.. toctree::
   :maxdepth: 1
   :caption: Solvers
   :name: sec-solvers

   advanced/askadam
   advanced/askadam_convergence
   advanced/askadam_parameter_transform
   advanced/askadam_learning_rate
   advanced/regularisation
   advanced/mcmc
   advanced/mcmc_sampler_options
   advanced/mcmc_bayes
   advanced/automatic_memory_management

.. toctree::
   :maxdepth: 1
   :caption: Tutorials
   :name: sec-tutorial

   tutorial/askadam_basic_tutorial
   tutorial/askadam_basicND_tutorial
   tutorial/mcmc_basic_tutorial
   tutorial/mcmc_metropolishastings_tutorial
   tutorial/mcmc_affineinvariantensemble_tutorial
   tutorial/mcmc_bayes_tutorial
   getting_started/designing_model
   tutorial/writing_a_new_model

.. toctree::
   :maxdepth: 1
   :caption: API reference
   :name: sec-api

   api/askadam/optimisation
   api/mcmc/optimisation
   api/mcmc/metropolis_hastings
   api/mcmc/goodman_weare
   api/mcmc_bayes/optimisation
   api/mcmc_bayes/run_two_stage
   api/mcmc_bayes/estimate_hyper_subset
