module ContextEncoders

using GenerativeModelProtocols
using Compat: @compat

import Lux
import Enzyme
import Random

import GenerativeModelProtocols: input_size
import GenerativeModelProtocols: output_size

import GenerativeModelProtocols: _input_size
import GenerativeModelProtocols: _output_size
import GenerativeModelProtocols: _eval
import GenerativeModelProtocols: _print_chains
import GenerativeModelProtocols: _print_layers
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

macro default_print_padding()
    return GenerativeModelProtocols.@default_print_padding()
end

function (context_encoder::AbstractContextEncoder)(y::AbstractMatrix)
    return _eval(context_encoder, y)
end

function _loss(::AbstractContextEncoder, y::AbstractMatrix)
    return zero(eltype(y))
end

function input_size(context_encoder::AbstractContextEncoder)
    return _input_size(context_encoder)
end

function output_size(context_encoder::AbstractContextEncoder)
    return _output_size(context_encoder)
end

include("chain.jl")
include("identity.jl")
include("transformer.jl")

end
