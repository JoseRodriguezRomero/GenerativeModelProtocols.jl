function _save_encode(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    f(x) = GenerativeModelProtocols._encode(protocol.model, x)

    input_size = GenerativeModelProtocols.input_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(file_name, f, ONNXExport.TypeInfo(precision, input_size, :A))
end

function _save_decode(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    f(z) = GenerativeModelProtocols._decode(protocol.model, z)

    latent_size = GenerativeModelProtocols.latent_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(file_name, f, ONNXExport.TypeInfo(precision, latent_size, :A))
end

function _save_categorize(file_name::String, protocol::GenerativeModelProtocols.GenerativeModelProtocol, ::GenerativeModelProtocols.GenerativeAdversarialNetwork)
    f(x) = GenerativeModelProtocols._categorize(protocol.model, x)

    input_size = GenerativeModelProtocols.input_size(protocol)
    precision = GenerativeModelProtocols._precision(protocol.model)
    ONNXExport.save(file_name, f, ONNXExport.TypeInfo(precision, input_size, :A))
end
