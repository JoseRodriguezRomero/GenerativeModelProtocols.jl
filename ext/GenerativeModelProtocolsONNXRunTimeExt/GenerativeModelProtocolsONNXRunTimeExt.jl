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

function _onnx_tensor_info(session::ONNXRunTime.InferenceSession, io::Symbol)
    api = session.api
    type_info_ptr = Ref{Ptr{Cvoid}}(C_NULL)
    get_type_info = io == :input ? api.SessionGetInputTypeInfo : api.SessionGetOutputTypeInfo
    status = @ccall $(get_type_info)(
        session.session::Ptr{Cvoid},
        Csize_t(0)::Csize_t,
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

function _onnx_tensor_dimensions(session::ONNXRunTime.InferenceSession, io::Symbol)::Vector{Int64}
    tensor_info = _onnx_tensor_info(session, io)
    return ONNXRunTime.CAPI.GetDimensions(session.api, tensor_info)
end

function _onnx_size(session::ONNXRunTime.InferenceSession, io::Symbol)::Int
    dims = _onnx_tensor_dimensions(session, io)
    dimension_index = findlast(dimension -> dimension > 0, dims)
    isnothing(dimension_index) && throw(ArgumentError(
        "The ONNX session does not declare a static $(io) feature dimension."
    ))
    return Int(dims[dimension_index])
end

function GenerativeModelProtocols._input_size(model::ONNXModel)::Int
    if !isnothing(model.eval)
        return size(GenerativeModelProtocols._eval(model, 1), 1)
    elseif !isnothing(model.encode)
        return _onnx_size(model.encode, :input)
    elseif !isnothing(model.decode)
        return _onnx_size(model.decode, :output)
    elseif !isnothing(model.categorize)
        return _onnx_size(model.categorize, :input)
    else
        throw(ArgumentError("Cannot infer the data-space size from an ONNXModel with no loaded sessions."))
    end
end

function GenerativeModelProtocols._latent_size(model::ONNXModel)::Int
    if !isnothing(model.encode)
        return _onnx_size(model.encode, :output)
    elseif !isnothing(model.decode)
        return _onnx_size(model.decode, :input)
    elseif !isnothing(model.categorize)
        return _onnx_size(model.categorize, :output)
    elseif !isnothing(model.eval)
        return GenerativeModelProtocols._input_size(model)
    else
        throw(ArgumentError("Cannot infer the latent size from an ONNXModel with no loaded sessions."))
    end
end

function GenerativeModelProtocols._output_size(model::ONNXModel)::Int
    if !isnothing(model.eval)
        return size(GenerativeModelProtocols._eval(model, 1), 1)
    elseif !isnothing(model.decode)
        return _onnx_size(model.decode, :output)
    elseif !isnothing(model.encode)
        return _onnx_size(model.encode, :output)
    elseif !isnothing(model.categorize)
        return _onnx_size(model.categorize, :output)
    else
        throw(ArgumentError("Cannot infer the output size from an ONNXModel with no loaded sessions."))
    end
end

function GenerativeModelProtocols._precision(model::ONNXModel)::Type
    session = if !isnothing(model.eval)
        model.eval
    elseif !isnothing(model.decode)
        model.decode
    elseif !isnothing(model.encode)
        model.encode
    elseif !isnothing(model.categorize)
        model.categorize
    else
        throw(ArgumentError("Cannot infer the precision from an ONNXModel with no loaded sessions."))
    end

    tensor_info = _onnx_tensor_info(session, :output)
    element_type = ONNXRunTime.CAPI.GetTensorElementType(session.api, tensor_info)
    return ONNXRunTime.CAPI.juliatype(element_type)
end

function GenerativeModelProtocols._eval(model::ONNXModel, n_samples::Int)
    isnothing(model.eval) && throw(ArgumentError("This ONNXModel has no eval session."))
    input_label = only(ONNXRunTime.input_names(model.eval))
    output_label = only(ONNXRunTime.output_names(model.eval))

    return permutedims(Matrix(model.eval(Dict(input_label => [n_samples;;]))[output_label]))
end

function GenerativeModelProtocols._eval(model::ONNXModel)
    return GenerativeModelProtocols._eval(model, 1)[:]
end

function GenerativeModelProtocols._encode(model::ONNXModel, x::Matrix)::Matrix
    isnothing(model.encode) && throw(ArgumentError("This ONNXModel has no encode session."))
    input_label = only(ONNXRunTime.input_names(model.encode))
    output_label = only(ONNXRunTime.output_names(model.encode))

    return permutedims(Matrix(model.encode(Dict(input_label => permutedims(x)))[output_label]))
end

function GenerativeModelProtocols._encode(model::ONNXModel, x::Vector)::Vector
    return GenerativeModelProtocols._encode(model, reshape(x, :, 1))[:] 
end

function GenerativeModelProtocols._decode(model::ONNXModel, z::Matrix)::Matrix
    isnothing(model.decode) && throw(ArgumentError("This ONNXModel has no decode session."))
    input_label = only(ONNXRunTime.input_names(model.decode))
    output_label = only(ONNXRunTime.output_names(model.decode))

    return permutedims(Matrix(model.decode(Dict(input_label => permutedims(z)))[output_label]))
end

function GenerativeModelProtocols._decode(model::ONNXModel, z::Vector)::Vector
    return GenerativeModelProtocols._decode(model, reshape(z, :, 1))[:] 
end

function GenerativeModelProtocols._categorize(model::ONNXModel, x::Matrix)::Matrix
    isnothing(model.categorize) && throw(ArgumentError("This ONNXModel has no categorize session."))
    input_label = only(ONNXRunTime.input_names(model.categorize))
    output_label = only(ONNXRunTime.output_names(model.categorize))

    return permutedims(Matrix(model.categorize(Dict(input_label => permutedims(x)))[output_label]))
end

function GenerativeModelProtocols._categorize(model::ONNXModel, x::Vector)::Vector
    return GenerativeModelProtocols._categorize(model, reshape(x, :, 1))[:]
end



end
