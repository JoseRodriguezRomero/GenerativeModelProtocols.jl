function _save_encode(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    f(x) = GenerativeModelProtocols._encode(protocol, x)

    input_size = GenerativeModelProtocols.input_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(file_name, f, ONNXExport.ArraySpec(precision, input_size, :A))
end

function _save_decode(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    f(z) = GenerativeModelProtocols._decode(protocol, z)

    latent_size = GenerativeModelProtocols.latent_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(file_name, f, ONNXExport.ArraySpec(precision, latent_size, :A))
end

function _save_categorize(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    f(x) = GenerativeModelProtocols._categorize(protocol, x)

    input_size = GenerativeModelProtocols.input_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(file_name, f, ONNXExport.ArraySpec(precision, input_size, :A))
end
