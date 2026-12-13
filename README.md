<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg">
    <img src="docs/src/assets/logo.svg" alt="GenerativeModelProtocols.jl logo" width="600">
  </picture>
</p>

[![CI](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.jl/actions/workflows/ci.yml/badge.svg)](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.jl/actions/workflows/ci.yml)
[![docs](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.jl/actions/workflows/documentation.yml/badge.svg)](https://github.com/JoseRodriguezRomero/GenerativeModelProtocols.jl/actions/workflows/documentation.yml)
[![codecov](https://codecov.io/gh/JoseRodriguezRomero/GenerativeModelProtocols.jl/graph/badge.svg?token=3I64XP0CQ2)](https://codecov.io/gh/JoseRodriguezRomero/GenerativeModelProtocols.jl)

[![Aqua QA](https://juliatesting.github.io/Aqua.jl/dev/assets/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)

# GenerativeModelProtocols.jl

A unified Julia framework for building, training, and deploying generative 
models. 

This library wraps diverse architectures into a consistent 
`AbstractGenerativeModel` interface. Built on top of 
[`Lux.jl`](https://lux.csail.mit.edu/stable/), it delivers a developer-friendly 
experience with native GPU acceleration and maintainable code.

## Key Features

* **Unified Interface**: Standardized protocol for all generative architectures.
* **Lux Ecosystem**: Seamless integration with modern [`Lux.jl`](https://lux.csail.mit.edu/stable/) neural networks.
* **Hardware Accelerated**: Out-of-the-box support for execution on GPUs.
* **Model Persistence**: Built-in serialization mechanisms to save and 
resume workflows.

## Storage & Serialization

The package supports saving and loading trained model states for sharing and 
reuse. 

To keep the core package lightweight, serialization is handled via package 
extensions. Loading [`FileIO.jl`](https://github.com/juliaio/fileio.jl) and 
[`HDF5.jl`](https://github.com/JuliaIO/HDF5.jl) in your environment 
automatically enables the [HDF5](https://hdfgroup.org) storage backend.

Loading [`ONNXExport.jl`](https://github.com/martinkjlarsson/ONNXExport.jl) 
enables [ONNX](https://onnx.ai/) export for supported generative protocols. 
Importing ONNX models, even if not trained or implemented in this module, is 
also possible by loading 
[`ONNXRunTime.jl`](https://github.com/jw3126/ONNXRunTime.jl).

## Supported Architectures

While the library includes built-in implementations of popular generative 
models, it is built for extensibility. You can easily integrate custom 
architectures by subtyping the `AbstractGenerativeModel` interface and 
implementing the required protocol methods.

The currently built-in generative model architectures are:

* (Hierarchical) [Variational Autoencoders](https://arxiv.org/abs/1312.6114)
* [Gaussian Mixture Models](https://link.springer.com/rwe/10.1007/978-0-387-73003-5_196)
* [Diffusion Models](https://arxiv.org/abs/1503.03585)
* [Generative Adversarial Networks](https://arxiv.org/abs/1406.2661)
* [Normalizing Flows](https://arxiv.org/abs/1505.05770)
