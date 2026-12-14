module GenerativeModelProtocolsONNXExportExt

import GenerativeModelProtocols
import ONNXExport
import MLUtils
import Lux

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

function _save(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.AbstractGenerativeModel)
    f(n) = GenerativeModelProtocols._eval(protocol, n[1])
    ONNXExport.save(file_name, f, ONNXExport.ArraySpec(Int64, 1, 1))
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
    _save(file_name, protocol, protocol.model; kwargs...)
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
    if f == :encode
        _save_encode(file_name, protocol, protocol.model; kwargs...)
    elseif f == :decode
        _save_decode(file_name, protocol, protocol.model; kwargs...)
    elseif f == :categorize
        _save_categorize(file_name, protocol, protocol.model; kwargs...)
    else
        throw(ArgumentError("$(nameof(f)) : Unsupported function/method for ONNX export."))
    end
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
