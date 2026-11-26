.. gacelle-documentation documentation master file, created by
   sphinx-quickstart on Tue Sep 24 13:55:36 2024.
   You can adapt this file completely to your liking, but it should at least
   contain the root `toctree` directive.

GACELLE Documentation
=====================

Welcome to the GACELLE documentation! Here you can find all the documents related to *GACELLE*.

*GACELLE* is a Matlab package that combines the flexibility of either conventional voxel-wise nonlinear-least-square(NLLS) optimization(askAdam) or Markov-chain-Monte-Carlo(MCMC) sampling with the high computational efficiency of GPU processing, for high throughput estimation tasks.

Table of Contents
=================

.. toctree::
   :maxdepth: 1
   :caption: Installation
   :name: sec-install

   installation/installation

.. toctree::
   :maxdepth: 1
   :caption: Getting started
   :name: sec-getstart

   getting_started/introduction
   getting_started/output_handling
   getting_started/designing_model
   getting_started/Release-note

.. toctree::
   :maxdepth: 1
   :caption: Tutorial
   :name: sec-tutorial

   tutorial/askadam_basic_tutorial
   tutorial/askadam_basicND_tutorial
   tutorial/mcmc_basic_tutorial
   tutorial/mcmc_metropolishastings_tutorial
   tutorial/mcmc_affineinvariantensemble_tutorial
   tutorial/mcmc_bayes_tutorial
   tutorial/writing_a_new_model

.. toctree::
   :maxdepth: 1
   :caption: Advanced
   :name: sec-advanced

   advanced/automatic_memory_management
   advanced/askadam_convergence
   advanced/askadam_parameter_transform
   advanced/askadam_learning_rate
   advanced/mcmc_sampler_options
   advanced/mcmc_bayes

.. toctree::
   :maxdepth: 1
   :caption: Supported models
   :name: sec-supportedmodel

   supported_models/AxCaliberSMT
   supported_models/MEAxCaliberSMT
   supported_models/SANDI
   supported_models/NEXI
   supported_models/mcmicro
   supported_models/NODDI
   supported_models/MAPMRI
   supported_models/IVIM
   supported_models/DTI
   supported_models/DKI
   supported_models/GREMWI
   supported_models/MCRMWI
   supported_models/JointR1R2star
   supported_models/R2starMapping
   supported_models/PDF
   supported_models/mcTFI

.. toctree::
   :maxdepth: 1
   :caption: Tips and Tricks
   :name: sec-tips

   tipsandtricks/general

.. toctree::
   :maxdepth: 1
   :caption: API
   :name: sec-api

   api/askadam/optimisation
   api/mcmc/optimisation
   api/mcmc/metropolis_hastings
   api/mcmc/goodman_weare
   api/mcmc_bayes/optimisation
   api/mcmc_bayes/run_two_stage
   api/mcmc_bayes/estimate_hyper_subset

.. Indices and tables
.. ==================

.. * :ref:`genindex`
.. * :ref:`modindex`
.. * :ref:`search`
