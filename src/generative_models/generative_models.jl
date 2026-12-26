module GenerativeModels

using GenerativeModelProtocols
using DocStringExtensions
using Optimisers
using StatsBase
using MLUtils
using Random
using Lux

using Compat: @compat

import Lux
import Enzyme

import GenerativeModelProtocols: input_size
import GenerativeModelProtocols: output_size
import GenerativeModelProtocols: latent_size

import GenerativeModelProtocols: _train!
import GenerativeModelProtocols: _precision
import GenerativeModelProtocols: _sample
import GenerativeModelProtocols: _encode
import GenerativeModelProtocols: _decode
import GenerativeModelProtocols: _input_size
import GenerativeModelProtocols: _output_size
import GenerativeModelProtocols: _latent_size
import GenerativeModelProtocols: _categorize
import GenerativeModelProtocols: _print_chains
import GenerativeModelProtocols: _print_layers
import GenerativeModelProtocols: _load_data
import GenerativeModelProtocols: _initial_step
import GenerativeModelProtocols: _train_step_device_dispatch
import GenerativeModelProtocols: _print_trace_iter
import GenerativeModelProtocols: _to_named_tuple
import GenerativeModelProtocols: _sample_base_tabular_denoiser
import GenerativeModelProtocols: _tabular_time_embedding
import GenerativeModelProtocols: _scan_denoiser_layers
import GenerativeModelProtocols: _scan 
import GenerativeModelProtocols: _named_tuples_from_tuple
import GenerativeModelProtocols: _is_empty_state_tree
import GenerativeModelProtocols: _compatible_neural_networks
import GenerativeModelProtocols: _flatten_parameters
import GenerativeModelProtocols: _apply_chain
import GenerativeModelProtocols: _apply_chain_packed
import GenerativeModelProtocols: _eval
import GenerativeModelProtocols: _conditioned_variables

macro tabular_denoiser_default_max_period()
    return GenerativeModelProtocols.@tabular_denoiser_default_max_period()
end

macro default_main_group_name()
    return GenerativeModelProtocols.@default_main_group_name()
end

macro default_generative_model_group_name()
    return GenerativeModelProtocols.@default_generative_model_group_name()
end

macro default_tabular_denoiser_group_name()
    return GenerativeModelProtocols.@default_tabular_denoiser_group_name()
end

macro default_print_padding()
    return GenerativeModelProtocols.@default_print_padding()
end

function input_size(model::AbstractGenerativeModel)
    return _input_size(model)
end

function output_size(model::AbstractGenerativeModel)
    return _output_size(model)
end

function latent_size(model::AbstractGenerativeModel)
    return _latent_size(model)
end

# Generative models
include("diffusion_model.jl")
include("normalizing_flow.jl")
include("gaussian_mixture_model.jl")
include("variational_autoencoder.jl")
include("generative_adversarial_network.jl")

# Exporting
include("onnx_model.jl")

end
