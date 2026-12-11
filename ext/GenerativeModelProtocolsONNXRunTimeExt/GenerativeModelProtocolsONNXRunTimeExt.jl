module GenerativeModelProtocolsONNXRunTimeExt

import GenerativeModelProtocols
import ONNXRunTime
using DocStringExtensions

"""
$TYPEDEF

A convenience structure representing a generative model loaded from 
user-provided ONNX files. To use this convenience structure please load 
`ONNXRunTime`.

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

function GenerativeModelProtocols._eval(model::ONNXModel, n_samples::Int)
    input_label = model.input_names[1]
    output_label = model.output_names[1]

    return Matrix(model(Dict(input_label => [n_samples;;]))[output_label])
end

function GenerativeModelProtocols._eval(model::ONNXModel)
    return GenerativeModelProtocols._eval(model, 1)[:]
end

function GenerativeModelProtocols._encode(model::ONNXModel, x::Matrix)::Matrix
    input_label = model.input_names[1]
    output_label = model.output_names[1]

    return Matrix(model(Dict(input_label => x))[output_label])
end

function GenerativeModelProtocols._encode(model::ONNXModel, x::Vector)::Vector
    return GenerativeModelProtocols._encode(model, reshape(x, :, 1))[:] 
end

function GenerativeModelProtocols._decode(model::ONNXModel, z::Matrix)::Matrix
    input_label = model.input_names[1]
    output_label = model.output_names[1]

    return Matrix(model(Dict(input_label => z))[output_label])
end

function GenerativeModelProtocols._decode(model::ONNXModel, z::Vector)::Vector
    return GenerativeModelProtocols._decode(model, reshape(z, :, 1))[:] 
end



end
