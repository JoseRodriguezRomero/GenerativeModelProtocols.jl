module GenerativeModelProtocolsONNXExportExt

import GenerativeModelProtocols
import ONNXExport
import MLUtils
import Lux

GenerativeModels = GenerativeModelProtocols.GenerativeModels
GenerativeModelProtocols._is_scan_tracing_input(::ONNXExport.ProbeArray) = true

function GenerativeModelProtocols._scan(
    f,
    state::ONNXExport.ProbeArray,
    scan_input::AbstractArray;
    input_axis::Int,
)
    states, _ = ONNXExport.scan_onnx(
        (state,),
        (ONNXExport.probe(scan_input),);
        scan_input_axes = (input_axis,),
        scan_output_axes = (1,),
        scan_output_directions = (false,),
    ) do state, input
        return f(state, input), fill(zero(eltype(state)))
    end
    return states[1]
end

_base_sample(protocol) = n_samples -> GenerativeModelProtocols._sample(protocol, n_samples[])
_base_encode(protocol) = decoded_data -> GenerativeModelProtocols._encode(protocol, decoded_data)
_base_decode(protocol) = encoded_data -> GenerativeModelProtocols._decode(protocol, encoded_data)
_base_categorize(protocol) = input_data -> GenerativeModelProtocols._categorize(protocol, input_data)

function _base_save_sample(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.AbstractGenerativeModel)
    ONNXExport.save(
        file_name,
        _base_sample(protocol),
        ONNXExport.ArraySpec(Int64; name = "n_samples");
        output_names = ("synthetic_data",),
    )
end

function _base_save_encode(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol)
    input_size = GenerativeModelProtocols.input_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(
        file_name,
        _base_encode(protocol),
        ONNXExport.ArraySpec(precision, input_size, :A; name = "decoded_data");
        output_names = ("encoded_data",),
    )
end

function _base_save_decode(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol)
    latent_size = GenerativeModelProtocols.latent_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(
        file_name,
        _base_decode(protocol),
        ONNXExport.ArraySpec(precision, latent_size, :A; name = "encoded_data");
        output_names = ("decoded_data",),
    )
end

function _base_save_categorize(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol)
    input_size = GenerativeModelProtocols.input_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(
        file_name,
        _base_categorize(protocol),
        ONNXExport.ArraySpec(precision, input_size, :A; name = "input_data");
        output_names = ("output",),
    )
end

function _save_sample(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, model::GenerativeModelProtocols.AbstractGenerativeModel)
    _base_save_sample(file_name, protocol, model)
end

function _save_encode(::String, ::GenerativeModelProtocols.GenerativeModelProtocol, model::GenerativeModelProtocols.AbstractGenerativeModel)
    throw(ArgumentError("encode : Unsupported function/method for $(nameof(typeof(model))) export."))
end

function _save_decode(::String, ::GenerativeModelProtocols.GenerativeModelProtocol, model::GenerativeModelProtocols.AbstractGenerativeModel)
    throw(ArgumentError("decode : Unsupported function/method for $(nameof(typeof(model))) export."))
end

function _save_categorize(::String, ::GenerativeModelProtocols.GenerativeModelProtocol, model::GenerativeModelProtocols.AbstractGenerativeModel)
    throw(ArgumentError("categorize : Unsupported function/method for $(nameof(typeof(model))) export."))
end

"""
    ONNXExport.save(
        file_name::String,
        protocol::GenerativeModelProtocols.GenerativeModelProtocol, 
        f::Symbol)

Exports the user-selected inference method as a consumable ONNX file.

Load `ONNXExport` to use this method.

# Arguments
 - `file_name::String` : The name of the file to be saved.
 - `protocol::GenerativeModelProtocol` : The generative model protocol to use.
 - `f::Symbol` : The inference method to be exported (supported values are `:encode`, `:decode` and `:categorize`).
"""
function ONNXExport.save(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, f::Symbol; kwargs...)
    if f == :sample
        _save_sample(file_name, protocol, protocol.model; kwargs...)
    elseif f == :encode
        _save_encode(file_name, protocol, protocol.model; kwargs...)
    elseif f == :decode
        _save_decode(file_name, protocol, protocol.model; kwargs...)
    elseif f == :categorize
        _save_categorize(file_name, protocol, protocol.model; kwargs...)
    else
        throw(ArgumentError("$(nameof(f)) : Unsupported function/method for ONNX export."))
    end
end

"""
    ONNXExport.save(
        file_name::String,
        protocol::GenerativeModelProtocols.GenerativeModelProtocol)

Exports a consumable ONNX file to sample the generative model.

Load `ONNXExport` to use this method.

# Arguments
 - `file_name::String` : The name of the file to be saved.
 - `protocol::GenerativeModelProtocol` : The generative model protocol to use.
"""
function ONNXExport.save(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol; kwargs...)
    _save_sample(file_name, protocol, protocol.model; kwargs...)
end

using DocStringExtensions

include("ode_solvers/rk4.jl")
include("ode_solvers/tsit5.jl")
include("ode_solvers/euler.jl")
include("ode_solvers/heun.jl")

include("diffusion_model.jl")
include("gaussian_mixture_model.jl")
include("generative_adversarial_network.jl")
include("normalizing_flow.jl")
include("variational_autoencoder.jl")

end
