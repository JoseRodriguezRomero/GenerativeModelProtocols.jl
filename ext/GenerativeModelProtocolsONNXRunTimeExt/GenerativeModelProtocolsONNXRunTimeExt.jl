module GenerativeModelProtocolsONNXRunTimeExt

import GenerativeModelProtocols
import ONNXRunTime
using DocStringExtensions

"""
$TYPEDEF

A convenience structure representing a generative model loaded from 
user-provided ONNX files. To use this convenience structure please load 
`ONNXRunTime`.

Load `ONNXRunTime` to use this structure.

# Structure Fields
$TYPEDFIELDS
"""
@kwdef struct ONNXModel <: GenerativeModelProtocols.AbstractGenerativeModel
    """Inference session for generating samples from the model."""
    eval::Union{ONNXRunTime.InferenceSession, Nothing} = nothing
    """Inference session for encoding data-space inputs into latent representations."""
    encode::Union{ONNXRunTime.InferenceSession, Nothing} = nothing
    """Inference session for decoding latent representations into data-space outputs."""
    decode::Union{ONNXRunTime.InferenceSession, Nothing} = nothing
    """Inference session for predicting categories from data-space inputs."""
    categorize::Union{ONNXRunTime.InferenceSession, Nothing} = nothing
end

"""
    GenerativeModelProtocols.ONNXModel(;
        eval_path::String = "",
        encode_path::String = "",
        decode_path::String = "",
        categorize_path::String = "")

Convenience constructor to load ONNX session files for a ONNXModel instance.

Load `ONNXRunTime` to use this constructor.

# Keyword Arguments
 - `eval_path::String` : File path for the inference session for generating samples from the model.
 - `encode_path::String` : File path for the inference session for encoding data-space inputs into latent representations.
 - `decode_path::String` : File path for the inference session for decoding latent representations into data-space outputs.
 - `categorize_path::String` : File path for the inference session for predicting categories from data-space inputs.
"""
function GenerativeModelProtocols.ONNXModel(;
    eval_path::String = "",
    encode_path::String = "",
    decode_path::String = "",
    categorize_path::String = ""
    )

    function load_inference_session(file_path::String)
        return isempty(file_path) ? nothing : ONNXRunTime.load_inference(file_path)
    end

    return ONNXModel(;
        eval       = load_inference_session(eval_path),
        encode     = load_inference_session(encode_path),
        decode     = load_inference_session(decode_path),
        categorize = load_inference_session(categorize_path)
    )
end

function _onnx_tensor_info(
    session::ONNXRunTime.InferenceSession,
    io::Symbol,
    name::String,
)
    names, get_type_info = if io === :input
        ONNXRunTime.input_names(session), session.api.SessionGetInputTypeInfo
    elseif io === :output
        ONNXRunTime.output_names(session), session.api.SessionGetOutputTypeInfo
    else
        throw(ArgumentError("ONNX tensor direction must be :input or :output, got :$io."))
    end
    index = findfirst(==(name), names)
    isnothing(index) && throw(ArgumentError("The ONNX session has no $(io) named $(name)."))

    api = session.api
    type_info_ptr = Ref{Ptr{Cvoid}}(C_NULL)
    status = @ccall $(get_type_info)(
        session.session::Ptr{Cvoid},
        Csize_t(index - 1)::Csize_t,
        type_info_ptr::Ptr{Ptr{Cvoid}},
    )::ONNXRunTime.CAPI.OrtStatusPtr
    type_info = ONNXRunTime.CAPI.into_julia(
        ONNXRunTime.CAPI.OrtTypeInfo, api, type_info_ptr, status, Any[session],
    )

    tensor_info_ptr = Ref{Ptr{Cvoid}}(C_NULL)
    status = @ccall $(api.CastTypeInfoToTensorInfo)(
        type_info::Ptr{Cvoid},
        tensor_info_ptr::Ptr{Ptr{Cvoid}},
    )::ONNXRunTime.CAPI.OrtStatusPtr
    ONNXRunTime.CAPI.check_and_release(api, status)

    return ONNXRunTime.CAPI.OrtTensorTypeAndShapeInfo(tensor_info_ptr[], Any[type_info])
end

function _onnx_tensor_dimensions(
    session::ONNXRunTime.InferenceSession,
    io::Symbol,
    name::String,
)::Vector{Int64}
    tensor_info = _onnx_tensor_info(session, io, name)
    return ONNXRunTime.CAPI.GetDimensions(session.api, tensor_info)
end

function _onnx_size(session::ONNXRunTime.InferenceSession, io::Symbol, name::String)::Int
    dims = _onnx_tensor_dimensions(session, io, name)
    dimension_index = findlast(dimension -> dimension > 0, dims)
    isnothing(dimension_index) && throw(ArgumentError(
        "The ONNX session does not declare a static $(io) feature dimension."
    ))
    return Int(dims[dimension_index])
end

function GenerativeModelProtocols._input_size(model::ONNXModel)::Int
    if !isnothing(model.eval)
        return _onnx_size(model.eval, :output, "synthetic_data")
    elseif !isnothing(model.encode)
        return _onnx_size(model.encode, :input, "decoded_data")
    elseif !isnothing(model.decode)
        return _onnx_size(model.decode, :output, "decoded_data")
    elseif !isnothing(model.categorize)
        return _onnx_size(model.categorize, :input, "input_data")
    else
        throw(ArgumentError("Cannot infer the data-space size from an ONNXModel with no loaded sessions."))
    end
end

function GenerativeModelProtocols._latent_size(model::ONNXModel)::Int
    if !isnothing(model.encode)
        return _onnx_size(model.encode, :output, "encoded_data")
    elseif !isnothing(model.decode)
        return _onnx_size(model.decode, :input, "encoded_data")
    elseif !isnothing(model.categorize)
        return _onnx_size(model.categorize, :output, "output")
    elseif !isnothing(model.eval)
        return GenerativeModelProtocols._input_size(model)
    else
        throw(ArgumentError("Cannot infer the latent size from an ONNXModel with no loaded sessions."))
    end
end

function GenerativeModelProtocols._output_size(model::ONNXModel)::Int
    if !isnothing(model.eval)
        return _onnx_size(model.eval, :output, "synthetic_data")
    elseif !isnothing(model.decode)
        return _onnx_size(model.decode, :output, "decoded_data")
    elseif !isnothing(model.encode)
        return _onnx_size(model.encode, :output, "encoded_data")
    elseif !isnothing(model.categorize)
        return _onnx_size(model.categorize, :output, "output")
    else
        throw(ArgumentError("Cannot infer the output size from an ONNXModel with no loaded sessions."))
    end
end

function GenerativeModelProtocols._precision(model::ONNXModel)::Type
    session, output_name = if !isnothing(model.eval)
        (model.eval, "synthetic_data")
    elseif !isnothing(model.decode)
        (model.decode, "decoded_data")
    elseif !isnothing(model.encode)
        (model.encode, "encoded_data")
    elseif !isnothing(model.categorize)
        (model.categorize, "output")
    else
        throw(ArgumentError("Cannot infer the precision from an ONNXModel with no loaded sessions."))
    end

    tensor_info = _onnx_tensor_info(session, :output, output_name)
    element_type = ONNXRunTime.CAPI.GetTensorElementType(session.api, tensor_info)
    return ONNXRunTime.CAPI.juliatype(element_type)
end

function GenerativeModelProtocols._sample(model::ONNXModel, n_samples::Int)
    isnothing(model.eval) && throw(ArgumentError("This ONNXModel has no eval session."))
    input_label = "n_samples"
    output_label = "synthetic_data"
    input_dims = _onnx_tensor_dimensions(model.eval, :input, input_label)
    all(dimension -> dimension <= 1, input_dims) || throw(ArgumentError(
        "The ONNX sample-count input must have a scalar or singleton shape."
    ))
    sample_count_input = fill(n_samples, ntuple(_ -> 1, length(input_dims)))

    return permutedims(Matrix(model.eval(Dict(input_label => sample_count_input))[output_label]))
end

function GenerativeModelProtocols._sample(model::ONNXModel)
    return GenerativeModelProtocols._sample(model, 1)[:]
end

function GenerativeModelProtocols._encode(model::ONNXModel, x::Matrix)::Matrix
    isnothing(model.encode) && throw(ArgumentError("This ONNXModel has no encode session."))
    input_label = "decoded_data"
    output_label = "encoded_data"

    return permutedims(Matrix(model.encode(Dict(input_label => permutedims(x)))[output_label]))
end

function GenerativeModelProtocols._encode(model::ONNXModel, x::Vector)::Vector
    return GenerativeModelProtocols._encode(model, reshape(x, :, 1))[:] 
end

function GenerativeModelProtocols._decode(model::ONNXModel, z::Matrix)::Matrix
    isnothing(model.decode) && throw(ArgumentError("This ONNXModel has no decode session."))
    input_label = "encoded_data"
    output_label = "decoded_data"

    return permutedims(Matrix(model.decode(Dict(input_label => permutedims(z)))[output_label]))
end

function GenerativeModelProtocols._decode(model::ONNXModel, z::Vector)::Vector
    return GenerativeModelProtocols._decode(model, reshape(z, :, 1))[:] 
end

function GenerativeModelProtocols._categorize(model::ONNXModel, x::Matrix)::Matrix
    isnothing(model.categorize) && throw(ArgumentError("This ONNXModel has no categorize session."))
    input_label = "input_data"
    output_label = "output"

    return permutedims(Matrix(model.categorize(Dict(input_label => permutedims(x)))[output_label]))
end

function GenerativeModelProtocols._categorize(model::ONNXModel, x::Vector)::Vector
    return GenerativeModelProtocols._categorize(model, reshape(x, :, 1))[:]
end

end
